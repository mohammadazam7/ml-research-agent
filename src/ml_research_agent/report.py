"""Turn a finished run into a report someone else can check.

``run_agent`` leaves three things in its working folder: ``runs.jsonl`` (one line per
script that ran), one folder per attempt with the script and its predictions, and,
written by this module, ``summary.json``: how the data was split and why, what was
withheld from the scripts and why, the baselines, and every attempt with its score.

``render`` reads those back and writes Markdown. It adds nothing that is not in the
files: no model is called, and no sentence describes the best script beyond showing it.
The report says what a reader should not conclude from it (one split, one seed, no
interval on the score), because a model card that only lists strengths is an advert.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ml_research_agent.baselines import HIGHER_IS_BETTER

if TYPE_CHECKING:
    from ml_research_agent.agent import Result

SUMMARY = "summary.json"


class ReportError(ValueError):
    """The folder does not hold a finished run."""


def summary(result: Result, target: str) -> dict[str, Any]:
    """Everything the report needs, as plain JSON values."""
    plan = result.plan
    return {
        "target": target,
        "metric": plan.metric,
        "higher_is_better": HIGHER_IS_BETTER[plan.metric],
        "split": {
            "strategy": plan.strategy.value,
            "column": plan.column,
            "test_share": plan.test_share,
            "seed": plan.seed,
            "reasons": list(plan.reasons),
        },
        "withheld": [{"column": w.column, "reason": w.reason} for w in result.withheld],
        "baselines": [
            {
                "baseline": s.baseline,
                "value": s.value,
                "train_rows": s.train_rows,
                "test_rows": s.test_rows,
                "features": s.features,
            }
            for s in result.baselines
        ],
        "attempts": [
            {
                "number": a.number,
                "status": a.status,
                "value": a.value,
                "seconds": a.seconds,
                "run_id": a.run_id,
                # What the model was told when the attempt was not scored: the reason.
                "feedback": None if a.status == "scored" else _first_line(a.feedback),
            }
            for a in result.attempts
        ],
        "best": None if result.best is None else result.best.number,
        "beats_baselines": result.beats_baselines,
        "stopped": result.stopped,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "best_interval": None if result.best_interval is None else list(result.best_interval),
    }


def _first_line(text: str, limit: int = 240) -> str:
    """The first line of ``text`` that says something, cut to ``limit`` characters."""
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    return line if len(line) <= limit else line[: limit - 3] + "..."


def write_summary(result: Result, target: str, workdir: Path) -> Path:
    path = workdir / SUMMARY
    path.write_text(json.dumps(summary(result, target), indent=2) + "\n", encoding="utf-8")
    return path


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def render(workdir: Path) -> str:
    """The Markdown report for the run in ``workdir``."""
    path = workdir / SUMMARY
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
        split, metric = s["split"], s["metric"]
        attempts, baselines = s["attempts"], s["baselines"]
        best = next((a for a in attempts if a["number"] == s["best"]), None)
        s["higher_is_better"], s["withheld"], s["stopped"], s["beats_baselines"]
        s["input_tokens"], s["output_tokens"], s["target"]
    except FileNotFoundError:
        raise ReportError(f"no {SUMMARY} in {workdir}; run 'mlagent run' there first") from None
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        raise ReportError(f"{path} is not a run summary: {err!r}") from None

    direction = "higher" if s["higher_is_better"] else "lower"
    lines = [f"# Predicting `{s['target']}`", ""]
    if best is None:
        lines.append(
            f"No experiment produced a valid score. The run stopped because {s['stopped']}."
        )
    else:
        verdict = "beats" if s["beats_baselines"] else "does not beat"
        lines.append(
            f"Best experiment: attempt {best['number']} with {metric} {best['value']:.4f} on the "
            f"held-out rows ({direction} is better). It {verdict} every baseline. "
            f"The run stopped because {s['stopped']}."
        )
        interval = s.get("best_interval")
        if interval is not None:
            lines.append(
                f"Resampling the held-out rows puts that score between {interval[0]:.4f} and "
                f"{interval[1]:.4f} (95% bootstrap interval)."
            )
            scored = [b for b in baselines if b["value"] is not None]
            if scored:
                pick = max if s["higher_is_better"] else min
                strongest = pick(scored, key=lambda b: b["value"])
                inside = interval[0] <= strongest["value"] <= interval[1]
                lines.append(
                    f"The strongest baseline, {strongest['baseline']} at {strongest['value']:.4f}, "
                    + (
                        "lies inside that interval, so the lead could come from which rows "
                        "were held out."
                        if inside
                        else "lies outside it."
                    )
                )

    by = f" on `{split['column']}`" if split["column"] else ""
    lines += [
        "",
        "## How it was evaluated",
        "",
        f"- Split: {split['strategy']}{by}, {split['test_share']:.0%} of rows held out, "
        f"seed {split['seed']}.",
    ]
    lines += [f"- Why: {reason}." for reason in split["reasons"]]
    if baselines:
        first = baselines[0]
        lines.append(
            f"- {first['train_rows']:,} training rows and {first['test_rows']:,} test rows."
        )
    lines.append(
        "- Scripts never saw the test targets. Each wrote predictions and the score was "
        "computed outside the script."
    )

    lines += ["", "## Withheld from the scripts", ""]
    if s["withheld"]:
        lines += ["| Column | Why |", "|---|---|"]
        lines += [f"| `{w['column']}` | {w['reason']} |" for w in s["withheld"]]
    else:
        lines.append("Nothing was withheld.")

    lines += ["", "## Baselines", "", f"| Baseline | {metric} | Features |", "|---|---|---|"]
    lines += [f"| {b['baseline']} | {b['value']:.4f} | {b['features']} |" for b in baselines]

    lines += [
        "",
        "## Experiments",
        "",
        f"| Attempt | Status | {metric} | Seconds | Run |",
        "|---|---|---|---|---|",
    ]
    for a in attempts:
        mark = " (best)" if best is not None and a["number"] == best["number"] else ""
        run = (a["run_id"] or "")[:8]
        lines.append(
            f"| {a['number']}{mark} | {a['status']} | {_number(a['value'])} | {a['seconds']:.1f} "
            f"| {run} |"
        )
    scored = sum(a["status"] == "scored" for a in attempts)
    values = sorted(
        a["value"] for a in attempts if a["status"] == "scored" and a["value"] is not None
    )
    if len(values) >= 3:
        middle = (
            values[len(values) // 2]
            if len(values) % 2
            else (values[len(values) // 2 - 1] + values[len(values) // 2]) / 2
        )
        worst, best_value = (
            (values[0], values[-1]) if s["higher_is_better"] else (values[-1], values[0])
        )
        lines += [
            "",
            f"Scored attempts ranged from {worst:.4f} to {best_value:.4f}, median {middle:.4f}. "
            "The gap between the best and the median is an upper bound on how much of the "
            "best score could be luck in choosing among attempts on the same rows.",
        ]
    lines += [
        "",
        f"{len(attempts)} experiment{'' if len(attempts) == 1 else 's'}, {scored} scored. "
        f"Tokens: {s['input_tokens']:,} in, {s['output_tokens']:,} out.",
    ]

    lost = [a for a in attempts if a["status"] != "scored"]
    if lost:
        lines += ["", "## Attempts that were not scored", ""]
        for a in lost:
            reason = a.get("feedback") or "no reason was recorded"
            lines.append(f"- Attempt {a['number']} ({a['status']}): {reason}")

    if best is not None:
        script = workdir / f"attempt_{best['number']:02d}" / "experiment.py"
        lines += ["", "## The best script", ""]
        if script.is_file():
            lines += ["```python", script.read_text(encoding="utf-8").rstrip(), "```"]
        else:
            lines.append(f"`{script.name}` is no longer in the run folder.")

    lines += [
        "",
        "## What this does not show",
        "",
        "- One split and one seed. The bootstrap interval covers which rows were held out, "
        "not a different way of splitting them, which would move the score too."
        if s.get("best_interval") is not None
        else "- One split and one seed. The score has no interval; a different split would "
        "move it.",
        "- The best attempt was chosen on the same held-out rows it is reported on, so the "
        "score is optimistic by an amount that grows with the number tried "
        f"({len(attempts)} here).",
        "- Nothing here checks fairness across groups, drift over time, or cost at "
        "prediction time.",
    ]
    return "\n".join(lines) + "\n"


def compare(workdirs: Sequence[Path]) -> str:
    """Several finished runs side by side, as a Markdown table.

    One row per run: what it predicted, the metric, the best score with its bootstrap
    interval (blank for runs saved before intervals existed) against the strongest
    baseline, and what the run cost in experiments and tokens. Runs are listed in the
    order given and are not ranked: scores on different targets, metrics or splits are
    not comparable, and the table says so under itself when the runs differ in those.
    """
    if not workdirs:
        raise ReportError("give at least one run folder")
    rows = []
    kinds = set()
    for workdir in workdirs:
        path = workdir / SUMMARY
        try:
            s = json.loads(path.read_text(encoding="utf-8"))
            best = next((a for a in s["attempts"] if a["number"] == s["best"]), None)
            higher = s["higher_is_better"]
            values = [b["value"] for b in s["baselines"]]
            bar = (max(values) if higher else min(values)) if values else None
            kinds.add((s["target"], s["metric"], s["split"]["strategy"], s["split"]["seed"]))
            scored = sum(a["status"] == "scored" for a in s["attempts"])
            margin = None if best is None or bar is None else best["value"] - bar
            interval = s.get("best_interval")
            spread = "" if interval is None else f"{interval[0]:.4f} to {interval[1]:.4f}"
            rows.append(
                f"| {workdir.name} | `{s['target']}` | {s['metric']} | "
                f"{_number(None if best is None else best['value'])} | {spread} | "
                f"{_number(bar)} | "
                f"{'' if margin is None else format(margin if higher else -margin, '+.4f')} | "
                f"{scored} of {len(s['attempts'])} | "
                f"{s['input_tokens'] + s['output_tokens']:,} |"
            )
        except FileNotFoundError:
            raise ReportError(f"no {SUMMARY} in {workdir}; run 'mlagent run' there first") from None
        except (json.JSONDecodeError, KeyError, TypeError) as err:
            raise ReportError(f"{path} is not a run summary: {err!r}") from None
    lines = [
        "| Run | Target | Metric | Best | 95% interval | Best baseline | Better by | Scored "
        "| Tokens |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    if len(kinds) > 1:
        lines += [
            "",
            "These runs differ in target, metric or split, so their scores are not comparable "
            "with each other. Compare each with its own baseline.",
        ]
    return "\n".join(lines) + "\n"
