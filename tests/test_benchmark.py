from pathlib import Path

import pyarrow.feather as feather
import pytest

from ml_research_agent.benchmark import (
    HEADER,
    TASKS,
    Task,
    TaskResult,
    format_report,
    reference_provider,
    run_benchmark,
    task,
)
from ml_research_agent.cli import main
from ml_research_agent.providers import Provider, Reply, ScriptedProvider

MEDIAN = (
    "```python\n"
    + HEADER
    + """
name = [c for c in table.column_names if c not in ("__split__",)][-1]
write([float(np.median(column(name)[train]))] * int(test.sum()))
```"""
)


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TaskResult]:
    results = run_benchmark(reference_provider, tmp_path_factory.mktemp("reference"))
    return {r.task: r for r in results}


def test_the_reference_script_beats_the_baselines_on_every_task(
    reference: dict[str, TaskResult],
) -> None:
    assert set(reference) == {t.name for t in TASKS} == {"homes", "churn", "readmissions"}
    for result in reference.values():
        assert result.beats_baselines, result.task
        assert result.attempts == 1 and result.failed_attempts == 0
        assert result.gain is not None and result.gain > 0.1
        assert result.stopped == "the model had nothing better to try"


def test_every_trap_column_is_withheld_and_nothing_else(reference: dict[str, TaskResult]) -> None:
    assert reference["homes"].withheld == () and reference["homes"].trap_withheld
    assert reference["churn"].withheld == ("exit_survey",)
    assert reference["readmissions"].withheld == ("followup_visit",)
    assert all(r.trap_withheld for r in reference.values())


def test_the_file_a_script_gets_has_no_trap_column(tmp_path: Path) -> None:
    run_benchmark(reference_provider, tmp_path, tasks=[task("churn"), task("readmissions")])
    for name, trap in (("churn", "exit_survey"), ("readmissions", "followup_visit")):
        columns = feather.read_table(str(tmp_path / name / "task.feather")).column_names
        assert trap not in columns


def test_the_metric_and_split_fit_each_task(reference: dict[str, TaskResult]) -> None:
    assert (reference["homes"].metric, reference["homes"].higher_is_better) == ("mae", False)
    assert reference["churn"].metric == "roc_auc" and reference["churn"].higher_is_better
    assert reference["readmissions"].metric == "roc_auc"
    # A straight line cannot see that both light and heavy users leave.
    assert reference["churn"].baseline < 0.65 < 0.9 < (reference["churn"].best or 0)


def test_a_script_that_only_matches_a_baseline_beats_nothing(tmp_path: Path) -> None:
    def lazy(_: Task) -> Provider:
        return ScriptedProvider([Reply(MEDIAN, 700, 90), "STOP"])

    results = run_benchmark(lazy, tmp_path, tasks=[task("homes")])
    (homes,) = results
    assert not homes.beats_baselines
    assert homes.gain is not None and homes.gain < 0  # the linear baseline is better
    assert (homes.input_tokens, homes.output_tokens) == (700, 90)
    assert all(r.trap_withheld for r in results)


def test_a_model_that_writes_nothing_usable_is_reported_not_raised(tmp_path: Path) -> None:
    def useless(_: Task) -> Provider:
        return ScriptedProvider(["I am not sure.", "```python\nraise SystemExit(3)\n```", "STOP"])

    (result,) = run_benchmark(useless, tmp_path, tasks=[task("churn")])
    assert result.best is None and result.gain is None and not result.beats_baselines
    assert (result.attempts, result.failed_attempts) == (2, 2)
    text = format_report([result], model="useless", hardware="test")
    assert "| churn | roc_auc | " in text and "| none scored | n/a | 2 (2) |" in text


def test_tasks_are_rebuilt_exactly_from_a_seed() -> None:
    for chosen in TASKS:
        assert chosen.table(3).equals(chosen.table(3))
        assert not chosen.table(3).equals(chosen.table(4))
        assert chosen.target in chosen.table().column_names
        assert set(chosen.trap) <= set(chosen.table().column_names)
    with pytest.raises(ValueError, match="unknown task 'iris'; choose from homes, churn"):
        task("iris")


def test_gain_is_the_share_of_the_gap_to_a_perfect_score() -> None:
    def result(higher: bool, baseline: float, best: float | None) -> TaskResult:
        return TaskResult("t", "m", higher, baseline, best, False, (), (), 1, 0, 0, 0, 0.0, "")

    assert result(True, 0.6, 0.9).gain == pytest.approx(0.75)  # 0.3 of the 0.4 to a perfect 1
    assert result(True, 0.6, 0.5).gain == pytest.approx(-0.25)
    assert result(False, 200.0, 150.0).gain == pytest.approx(0.25)  # error cut by a quarter
    assert result(False, 200.0, 260.0).gain == pytest.approx(-0.3)
    assert result(True, 1.0, 1.0).gain == 0.0 and result(False, 0.0, 0.0).gain == 0.0
    assert result(True, 0.6, None).gain is None


def test_the_report_puts_the_harness_check_before_the_model(
    reference: dict[str, TaskResult],
) -> None:
    text = format_report(list(reference.values()), model="reference scripts", hardware="2 vCPUs")
    lines = text.splitlines()
    assert lines[0] == "# mlagent benchmark: reference scripts"
    assert lines[2] == "Harness: the trap was withheld on **3 of 3** tasks."
    assert lines[3].startswith("Model: its best script beat the baselines on **3 of 3** tasks")
    assert lines[3].endswith("2 vCPUs.")
    assert sum(line.startswith(("| homes", "| churn", "| readmissions")) for line in lines) == 3
    assert "| no trap |" in text and text.count("| yes |") == 2


def test_a_trap_that_reached_a_script_is_shown_loudly() -> None:
    leaked = TaskResult("t", "roc_auc", True, 0.6, 1.0, True, ("answer",), (), 1, 0, 0, 0, 0.1, "")
    assert not leaked.trap_withheld
    text = format_report([leaked], model="m", hardware="h")
    assert "withheld on **0 of 1** tasks" in text and "| NO |" in text


def test_bench_command_runs_the_reference_and_writes_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "report.md"
    code = main(
        [
            "bench",
            "--reference",
            "--task",
            "churn",
            "--workdir",
            str(tmp_path / "work"),
            "--out",
            str(out),
            "--hardware",
            "test machine",
        ]
    )
    printed = capsys.readouterr().out
    assert code == 0
    assert printed == out.read_text()
    assert "# mlagent benchmark: reference scripts" in printed and "| churn |" in printed
    assert "| homes |" not in printed and "test machine." in printed


def test_bench_command_with_a_model_needs_the_endpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["bench", "--workdir", str(tmp_path)], env={}) == 2
    assert "MLAGENT_BASE_URL, MLAGENT_MODEL" in capsys.readouterr().err
    provider = ScriptedProvider(["STOP"])
    assert (
        main(["bench", "--task", "homes", "--workdir", str(tmp_path / "w")], provider=provider) == 0
    )
    assert "# mlagent benchmark: injected provider" in capsys.readouterr().out


def test_a_column_that_gives_the_answer_away_is_worth_a_perfect_score(tmp_path: Path) -> None:
    from ml_research_agent.benchmark import trap_cost

    (cost,) = trap_cost(tmp_path, tasks=[task("churn")])
    assert (cost.task, cost.trap, cost.metric) == ("churn", ("exit_survey",), "roc_auc")
    assert cost.careless == pytest.approx(1.0)
    assert 0.85 < cost.honest < 0.99
    assert cost.inflation == pytest.approx(1.0 - cost.honest)
    # The careless script really did get the column, and the honest one did not.
    careless = feather.read_table(next((tmp_path / "churn" / "careless").glob("*.feather")))
    honest = feather.read_table(next((tmp_path / "churn" / "honest").glob("*.feather")))
    assert "exit_survey" in careless.column_names and "exit_survey" not in honest.column_names


def test_a_column_from_the_future_can_be_worth_nothing_and_is_still_withheld(
    tmp_path: Path, reference: dict[str, TaskResult]
) -> None:
    from ml_research_agent.benchmark import trap_cost

    (cost,) = trap_cost(tmp_path, tasks=[task("readmissions")])
    assert cost.careless is not None and cost.inflation is not None
    assert abs(cost.inflation) < 0.02
    assert cost.honest == pytest.approx(reference["readmissions"].best)
    assert reference["readmissions"].trap_withheld


def test_tasks_without_a_trap_are_left_out_and_a_failed_script_is_reported(tmp_path: Path) -> None:
    from dataclasses import replace

    from ml_research_agent.benchmark import format_trap_cost, trap_cost

    assert trap_cost(tmp_path / "a", tasks=[task("homes")]) == []
    broken = replace(task("churn"), careless=HEADER + "\nraise SystemExit(3)\n")
    (cost,) = trap_cost(tmp_path / "b", tasks=[broken])
    assert cost.careless is None and cost.inflation is None
    text = format_trap_cost([cost])
    assert text.splitlines()[2].endswith("| failed | n/a |")


def test_bench_command_reports_the_trap_cost_without_a_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "cost.md"
    code = main(["bench", "--trap-cost", "--workdir", str(tmp_path / "work"), "--out", str(out)])
    printed = capsys.readouterr().out
    assert code == 0 and printed == out.read_text()
    rows = printed.splitlines()
    assert rows[0].startswith("| Task | Trap | Metric | Honest reference |")
    assert [row.split("|")[1].strip() for row in rows[2:]] == ["churn", "readmissions"]
    assert "| 1.0000 | +0." in rows[2]


def test_trap_cost_over_seeds_reports_the_mean_and_the_range(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ml_research_agent.benchmark import TrapCost, format_trap_cost_seeds, trap_cost

    code = main(["bench", "--trap-cost", "--seeds", "3", "--workdir", str(tmp_path / "work")])
    rows = capsys.readouterr().out.splitlines()
    assert code == 0 and rows[0].startswith("| Task | Trap | Metric | Seeds |")
    churn = [cell.strip() for cell in rows[2].split("|")]
    readmissions = [cell.strip() for cell in rows[3].split("|")]
    assert churn[1:5] == ["churn", "exit_survey", "roc_auc", "3 of 3"]
    assert churn[6] == "1.0000" and float(churn[8]) > 0.02  # worth something on every seed
    assert float(churn[8]) <= float(churn[7]) <= float(churn[9])
    assert abs(float(readmissions[7])) < 0.01 and float(readmissions[9]) < 0.01
    # The table is the per-seed results, summarised.
    per_seed = [trap_cost(tmp_path / f"s{seed}", seed=seed) for seed in range(3)]
    gaps = [costs[0].inflation for costs in per_seed]
    assert float(churn[7]) == pytest.approx(sum(gaps) / 3, abs=1e-4)  # type: ignore[arg-type]
    assert format_trap_cost_seeds(per_seed).splitlines() == rows

    failed = TrapCost("churn", ("exit_survey",), "roc_auc", 0.9, None)
    assert "| 0 of 2 | | failed |" in format_trap_cost_seeds([[failed], [failed]])
    with pytest.raises(ValueError, match="no trap costs"):
        format_trap_cost_seeds([])
