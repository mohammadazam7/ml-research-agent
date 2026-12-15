import json
from pathlib import Path

import pytest

from ml_research_agent.agent import run_agent
from ml_research_agent.benchmark import HEADER, reference_provider, task
from ml_research_agent.cli import main
from ml_research_agent.providers import ScriptedProvider
from ml_research_agent.report import SUMMARY, ReportError, render

BROKEN = f"```python\n{HEADER}\nraise SystemExit(3)\n```"


@pytest.fixture(scope="module")
def churn_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A real run on the churn task: one failed script, then the reference script."""
    workdir = tmp_path_factory.mktemp("churn")
    chosen = task("churn")
    good = f"```python\n{chosen.reference}```"
    run_agent(
        chosen.table(0), chosen.target, ScriptedProvider([BROKEN, good, "STOP"]), workdir=workdir
    )
    return workdir


def test_a_run_leaves_a_summary_that_matches_what_happened(churn_run: Path) -> None:
    s = json.loads((churn_run / SUMMARY).read_text())
    assert (s["target"], s["metric"], s["higher_is_better"]) == ("churned", "roc_auc", True)
    assert s["split"]["strategy"] == "random" and s["split"]["reasons"]
    assert [w["column"] for w in s["withheld"]] == ["exit_survey"]
    assert [(a["number"], a["status"]) for a in s["attempts"]] == [(1, "failed"), (2, "scored")]
    assert s["best"] == 2 and s["beats_baselines"] is True
    assert s["stopped"] == "the model had nothing better to try"
    assert s["attempts"][1]["value"] == pytest.approx(0.9347, abs=1e-4)


def test_the_report_states_the_result_the_evaluation_and_what_was_withheld(churn_run: Path) -> None:
    text = render(churn_run)
    lines = text.splitlines()
    assert lines[0] == "# Predicting `churned`"
    assert lines[2].startswith(
        "Best experiment: attempt 2 with roc_auc 0.9347 on the held-out rows (higher is better). "
        "It beats every baseline."
    )
    assert any(line.startswith("- Split: random, ") and "seed" in line for line in lines)
    assert any(line.startswith("| `exit_survey` | ") for line in lines)
    assert "| 1 | failed |  | " in text and "| 2 (best) | scored | 0.9347 | " in text
    assert "2 experiments, 1 scored. Tokens: 0 in, 0 out." in lines
    # The best script is shown as it was run.
    script = (churn_run / "attempt_02" / "experiment.py").read_text().rstrip()
    assert f"```python\n{script}\n```" in text
    assert "## What this does not show" in lines
    assert sum(line.startswith("| ") for line in lines) >= 8


def test_a_run_with_no_valid_score_says_so_and_shows_no_script(tmp_path: Path) -> None:
    chosen = task("homes")
    run_agent(chosen.table(0), chosen.target, ScriptedProvider([BROKEN, "STOP"]), workdir=tmp_path)
    text = render(tmp_path)
    assert "No experiment produced a valid score." in text
    assert "## The best script" not in text and "Nothing was withheld." in text


def test_a_missing_script_is_reported_not_invented(tmp_path: Path) -> None:
    chosen = task("homes")
    run_agent(chosen.table(0), chosen.target, reference_provider(chosen), workdir=tmp_path)
    (tmp_path / "attempt_01" / "experiment.py").unlink()
    assert "`experiment.py` is no longer in the run folder." in render(tmp_path)


def test_folders_without_a_finished_run_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match=r"no summary\.json"):
        render(tmp_path)
    (tmp_path / SUMMARY).write_text('{"target": "y"}')
    with pytest.raises(ReportError, match="not a run summary"):
        render(tmp_path)


def test_the_command_prints_or_writes_the_report(
    churn_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(churn_run)]) == 0
    assert capsys.readouterr().out == render(churn_run)
    out = tmp_path / "card.md"
    assert main(["report", str(churn_run), "--out", str(out)]) == 0
    assert out.read_text() == render(churn_run)
    assert f"report written to {out}" in capsys.readouterr().out
    assert main(["report", str(tmp_path / "nothing")]) != 0
    assert "mlagent: no summary.json" in capsys.readouterr().err


def test_several_runs_are_put_side_by_side_against_their_own_baselines(
    churn_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ml_research_agent.report import compare

    homes = task("homes")
    run_agent(homes.table(0), homes.target, reference_provider(homes), workdir=tmp_path / "homes")
    nothing = tmp_path / "nothing-scored"
    run_agent(homes.table(0), homes.target, ScriptedProvider([BROKEN, "STOP"]), workdir=nothing)

    text = compare([churn_run, tmp_path / "homes", nothing])
    lines = text.splitlines()
    assert lines[0].startswith(
        "| Run | Target | Metric | Best | 95% interval | Best baseline | Better by |"
    )
    churn = [cell.strip() for cell in lines[2].split("|")]
    assert churn[2:5] == ["`churned`", "roc_auc", "0.9347"]
    low, high = (float(v) for v in churn[5].split(" to "))
    assert low < 0.9347 < high
    assert float(churn[7]) == pytest.approx(0.9347 - float(churn[6]), abs=1e-4)
    assert churn[8] == "1 of 2"
    # For an error metric, lower is better, and "better by" is still positive.
    price = [cell.strip() for cell in lines[3].split("|")]
    assert price[3] in {"mae", "rmse"} and float(price[4]) < float(price[6])
    assert price[7].startswith("+")
    failed = [cell.strip() for cell in lines[4].split("|")]
    assert (failed[4], failed[5], failed[7], failed[8]) == ("", "", "", "0 of 1")
    assert lines[-1].endswith("Compare each with its own baseline.")

    same = compare([tmp_path / "homes", tmp_path / "homes"])
    assert "not comparable" not in same

    assert main(["report", str(churn_run), str(tmp_path / "homes")]) == 0
    assert capsys.readouterr().out == compare([churn_run, tmp_path / "homes"])
    with pytest.raises(ReportError, match=r"no summary\.json"):
        compare([churn_run, tmp_path / "missing"])


def test_the_report_says_why_each_lost_attempt_was_lost(churn_run: Path, tmp_path: Path) -> None:
    summary = json.loads((churn_run / SUMMARY).read_text())
    failed, scored = summary["attempts"]
    assert scored["feedback"] is None
    assert failed["feedback"] and "\n" not in failed["feedback"] and len(failed["feedback"]) <= 240
    text = render(churn_run)
    assert "## Attempts that were not scored" in text
    assert f"- Attempt 1 (failed): {failed['feedback']}" in text

    # A run where everything was scored has no such section.
    homes = task("homes")
    run_agent(homes.table(0), homes.target, reference_provider(homes), workdir=tmp_path)
    assert "Attempts that were not scored" not in render(tmp_path)

    # Summaries written before the reason was kept still render.
    for attempt in summary["attempts"]:
        del attempt["feedback"]
    (tmp_path / SUMMARY).write_text(json.dumps(summary))
    (tmp_path / "attempt_02").mkdir(exist_ok=True)
    assert "- Attempt 1 (failed): no reason was recorded" in render(tmp_path)


def test_long_and_multi_line_feedback_is_cut_to_its_first_line() -> None:
    from ml_research_agent.report import _first_line

    assert _first_line("\n\n  The script failed.\nTraceback...\n") == "The script failed."
    assert _first_line("x" * 500) == "x" * 237 + "..."
    assert _first_line("") == ""


def test_the_spread_of_scored_attempts_is_shown_when_there_are_three(tmp_path: Path) -> None:
    from ml_research_agent.benchmark import HEADER as H

    homes = task("homes")
    good = f"```python\n{homes.reference}```"
    mean_only = (
        f"```python\n{H}\nwrite(np.full(int(test.sum()), column('price')[train].mean()))\n```"
    )
    provider = ScriptedProvider([good, mean_only, good, "STOP"])
    run_agent(homes.table(0), homes.target, provider, workdir=tmp_path)
    s = json.loads((tmp_path / SUMMARY).read_text())
    values = sorted(a["value"] for a in s["attempts"] if a["status"] == "scored")
    assert len(values) == 3
    text = render(tmp_path)
    # An error metric: lower is better, so the worst is the largest value.
    assert f"ranged from {values[-1]:.4f} to {values[0]:.4f}, median {values[1]:.4f}" in text


def test_no_spread_line_with_fewer_than_three_scored_attempts(churn_run: Path) -> None:
    assert "Scored attempts ranged" not in render(churn_run)


def test_the_best_score_comes_with_a_bootstrap_interval(churn_run: Path, tmp_path: Path) -> None:
    s = json.loads((churn_run / SUMMARY).read_text())
    low, high = s["best_interval"]
    assert low < s["attempts"][1]["value"] < high
    text = render(churn_run)
    assert f"between {low:.4f} and {high:.4f} (95% bootstrap interval)" in text
    assert "The score has no interval" not in text
    # Summaries written before the interval existed still render, with the old caveat.
    del s["best_interval"]
    (tmp_path / SUMMARY).write_text(json.dumps(s))
    assert "The score has no interval" in render(tmp_path)


def test_the_report_says_whether_the_strongest_baseline_is_inside_the_interval(
    churn_run: Path, tmp_path: Path
) -> None:
    s = json.loads((churn_run / SUMMARY).read_text())
    assert "lies outside it." in render(churn_run)
    low, high = s["best_interval"]
    strongest = max((b for b in s["baselines"] if b["value"] is not None), key=lambda b: b["value"])
    strongest["value"] = (low + high) / 2
    (tmp_path / SUMMARY).write_text(json.dumps(s))
    assert "lies inside that interval, so the lead could come from" in render(tmp_path)


def test_report_out_creates_missing_folders(churn_run: Path, tmp_path: Path) -> None:
    from ml_research_agent.cli import main

    target = tmp_path / "reports" / "december" / "churn.md"
    assert main(["report", str(churn_run), "--out", str(target)]) == 0
    assert target.read_text().startswith("# Predicting `churned`")
