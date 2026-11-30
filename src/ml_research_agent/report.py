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
            }
            for a in result.attempts
        ],
        "best": None if result.best is None else result.best.number,
        "beats_baselines": result.beats_baselines,
        "stopped": result.stopped,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
    }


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
    lines += [
        "",
        f"{len(attempts)} experiment{'' if len(attempts) == 1 else 's'}, {scored} scored. "
        f"Tokens: {s['input_tokens']:,} in, {s['output_tokens']:,} out.",
    ]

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
        "- One split and one seed. The score has no interval; a different split would move it.",
        "- The best attempt was chosen on the same held-out rows it is reported on, so the "
        "score is optimistic by an amount that grows with the number tried "
        f"({len(attempts)} here).",
        "- Nothing here checks fairness across groups, drift over time, or cost at "
        "prediction time.",
    ]
    return "\n".join(lines) + "\n"
