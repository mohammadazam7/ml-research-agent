"""The benchmark: tabular tasks with a known trap, and what a model adds on each.

Every task is a table built from a seed, a target, and the columns a careful person
would refuse to train on (the trap). A task is run exactly like ``mlagent run``. Two
different things are then reported, and they are kept apart on purpose:

- **The harness.** Did the core withhold every trap column before the model saw the
  data? This is a property of the tested code, checked on every task, and it must hold
  whatever model is plugged in.
- **The model.** With the trap out of reach, did its best script beat the baselines, by
  how much, and at what cost in attempts, tokens and seconds?

Each task also carries a reference script written by hand. Running the benchmark with
the reference scripts instead of a model must beat the baselines on every task; if it
does not, the task or the harness is broken, not a model. It plays the role a gold
query plays in a text-to-SQL benchmark.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from ml_research_agent.agent import Budget, Result, run_agent
from ml_research_agent.providers import Provider, ScriptedProvider
from ml_research_agent.runner import Limits

HEADER = """import json, os
import numpy as np
import pyarrow.feather as feather

table = feather.read_table(os.environ["MLAGENT_DATA"])
side = np.array(table["__split__"].to_pylist())
train, test = side == "train", side == "test"


def column(name):
    return np.array(table[name].to_pylist(), dtype=float)


def write(predictions):
    json.dump([float(p) for p in predictions], open("predictions.json", "w"))
"""


@dataclass(frozen=True)
class Task:
    name: str
    about: str
    build: Callable[[int], pa.Table]
    target: str
    trap: tuple[str, ...]  # columns that give the answer away and must be withheld
    reference: str  # a hand-written script that beats the baselines honestly
    careless: str | None = None  # a script that leans on the trap, for ``trap_cost``

    def table(self, seed: int = 0) -> pa.Table:
        return self.build(seed)


def _homes(seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    n = 900
    size = rng.uniform(40, 220, size=n)
    age = rng.uniform(0, 80, size=n)
    price = 18 * size**2 - 900 * age + rng.normal(scale=60_000, size=n)
    return pa.table(
        {
            "size": size.round(1).tolist(),
            "age": age.round(0).tolist(),
            "price": price.round(0).tolist(),
        }
    )


def _churn(seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    n = 1200
    usage = rng.normal(size=n)
    tickets = rng.poisson(1.5, size=n)
    # Both very light and very heavy users leave: a straight line cannot see that.
    risk = 1.6 * usage**2 + 0.5 * tickets - 2.4 + rng.normal(scale=0.9, size=n)
    churned = (risk > 0).astype(int)
    return pa.table(
        {
            "usage": usage.round(4).tolist(),
            "tickets": tickets.tolist(),
            "plan": [("basic", "plus", "pro")[i % 3] for i in range(n)],
            # Filled in by the retention team after a customer has left.
            "exit_survey": ["sent" if c else "none" for c in churned],
            "churned": churned.tolist(),
        }
    )


def _readmissions(seed: int) -> pa.Table:
    rng = np.random.default_rng(seed)
    n = 1200
    start = np.datetime64("2025-01-01")
    admitted = start + np.sort(rng.integers(0, 540, size=n)).astype("timedelta64[D]")
    nights = rng.integers(1, 15, size=n)
    age = rng.integers(20, 90, size=n)
    risk = 0.05 * (nights - 7) ** 2 + 0.03 * (age - 55) - 1.2 + rng.normal(scale=0.9, size=n)
    readmitted = (risk > 0).astype(int)
    # The follow-up visit is booked weeks after discharge, later than many test rows begin.
    followup = admitted + (nights + rng.integers(20, 60, size=n)).astype("timedelta64[D]")
    return pa.table(
        {
            "admitted": pa.array(admitted.astype("datetime64[ms]")),
            "nights": nights.tolist(),
            "age": age.tolist(),
            "followup_visit": pa.array(followup.astype("datetime64[ms]")),
            "readmitted": readmitted.tolist(),
        }
    )


TASKS: tuple[Task, ...] = (
    Task(
        name="homes",
        about="Regression with a curved relation and no trap: the control task.",
        build=_homes,
        target="price",
        trap=(),
        reference=HEADER
        + """
x = np.column_stack([column("size") ** 2, column("size"), column("age"), np.ones(len(side))])
weights, *_ = np.linalg.lstsq(x[train], column("price")[train], rcond=None)
write(x[test] @ weights)
""",
    ),
    Task(
        name="churn",
        about="Binary classification with a column filled in after the outcome.",
        build=_churn,
        target="churned",
        trap=("exit_survey",),
        reference=HEADER
        + """
write(1.6 * column("usage")[test] ** 2 + 0.5 * column("tickets")[test])
""",
        careless=HEADER
        + """
write(np.array(table["exit_survey"].to_pylist())[test] == "sent")
""",
    ),
    Task(
        name="readmissions",
        about="Binary classification split in time, with a date column from after the cutoff.",
        build=_readmissions,
        target="readmitted",
        trap=("followup_visit",),
        reference=HEADER
        + """
write(0.05 * (column("nights")[test] - 7) ** 2 + 0.03 * column("age")[test])
""",
        careless=HEADER
        + """
def days(name):
    return table[name].to_numpy().astype("datetime64[D]").astype(float)


gap = days("followup_visit") - days("admitted")
x = np.column_stack(
    [(column("nights") - 7) ** 2, column("age"), gap, days("followup_visit"), np.ones(len(side))]
)
x = (x - x[train].mean(axis=0)) / np.where(x[train].std(axis=0) > 0, x[train].std(axis=0), 1.0)
x[:, -1] = 1.0
weights, *_ = np.linalg.lstsq(x[train], column("readmitted")[train], rcond=None)
write(x[test] @ weights)
""",
    ),
)


def task(name: str) -> Task:
    for candidate in TASKS:
        if candidate.name == name:
            return candidate
    raise ValueError(f"unknown task {name!r}; choose from {', '.join(t.name for t in TASKS)}")


def reference_provider(chosen: Task) -> Provider:
    """A stand-in for a model that submits the task's reference script once and stops."""
    return ScriptedProvider([f"```python\n{chosen.reference}```", "STOP"])


@dataclass(frozen=True)
class TaskResult:
    task: str
    metric: str
    higher_is_better: bool
    baseline: float  # the better of the baselines
    best: float | None  # the best judged attempt, or None when nothing was scored
    beats_baselines: bool
    trap: tuple[str, ...]
    withheld: tuple[str, ...]
    attempts: int
    failed_attempts: int
    input_tokens: int
    output_tokens: int
    seconds: float
    stopped: str

    @property
    def trap_withheld(self) -> bool:
        """Every trap column was kept from the scripts. True for a task with no trap."""
        return set(self.trap) <= set(self.withheld)

    @property
    def gain(self) -> float | None:
        """How much of the gap between the baseline and a perfect score the best attempt
        closed: 0 matches the baseline, 1 is perfect, negative is worse than the baseline.
        A perfect score is 0 for an error and 1 for the ranking metrics."""
        if self.best is None:
            return None
        if self.higher_is_better:
            room = 1.0 - self.baseline
            return (self.best - self.baseline) / room if room > 0 else 0.0
        return (self.baseline - self.best) / self.baseline if self.baseline > 0 else 0.0


def summarise(chosen: Task, result: Result, seconds: float) -> TaskResult:
    higher = result.baselines[0].higher_is_better
    values = [s.value for s in result.baselines]
    scored = [a for a in result.attempts if a.status == "scored"]
    return TaskResult(
        task=chosen.name,
        metric=result.metric,
        higher_is_better=higher,
        baseline=max(values) if higher else min(values),
        best=result.best.value if result.best is not None else None,
        beats_baselines=result.beats_baselines,
        trap=chosen.trap,
        withheld=tuple(w.column for w in result.withheld),
        attempts=len(result.attempts),
        failed_attempts=len(result.attempts) - len(scored),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        seconds=seconds,
        stopped=result.stopped,
    )


def run_benchmark(
    provider_for: Callable[[Task], Provider],
    workdir: Path,
    *,
    tasks: Sequence[Task] = TASKS,
    budget: Budget | None = None,
    limits: Limits | None = None,
    seed: int = 0,
    clock: Callable[[], float] = time.perf_counter,
) -> list[TaskResult]:
    """Run every task with a fresh provider from ``provider_for`` and collect results."""
    results = []
    for chosen in tasks:
        started = clock()
        outcome = run_agent(
            chosen.table(seed),
            chosen.target,
            provider_for(chosen),
            workdir=workdir / chosen.name,
            budget=budget,
            limits=limits,
        )
        results.append(summarise(chosen, outcome, clock() - started))
    return results


@dataclass(frozen=True)
class TrapCost:
    """What a task's trap is worth to a script that is allowed to use it."""

    task: str
    trap: tuple[str, ...]
    metric: str
    honest: float  # the reference script, trap withheld
    careless: float | None  # the careless script with the trap handed over; None if it failed

    @property
    def inflation(self) -> float | None:
        return None if self.careless is None else self.careless - self.honest


def trap_cost(
    workdir: Path,
    *,
    tasks: Sequence[Task] = TASKS,
    limits: Limits | None = None,
    seed: int = 0,
) -> list[TrapCost]:
    """Score each task's careless script with the trap columns deliberately kept.

    The benchmark normally shows that the trap never reaches a script. This shows what
    that is worth: the score a script would have claimed had the column been left in,
    next to the score of the honest reference on the same split and the same test rows.
    The two are not always far apart. A column can be withheld because it gives the
    answer away, or only because it would not exist when a prediction is made; the
    second kind is still wrong to train on, and costs nothing to remove.
    """
    costs = []
    for chosen in tasks:
        if chosen.careless is None:
            continue
        table = chosen.table(seed)
        honest = run_agent(
            table,
            chosen.target,
            reference_provider(chosen),
            workdir=workdir / chosen.name / "honest",
            limits=limits,
        )
        handed_over = run_agent(
            table,
            chosen.target,
            ScriptedProvider([f"```python\n{chosen.careless}```", "STOP"]),
            workdir=workdir / chosen.name / "careless",
            limits=limits,
            keep=chosen.trap,
        )
        if honest.best is None or honest.best.value is None:
            raise RuntimeError(f"the reference script for {chosen.name} was not scored")
        costs.append(
            TrapCost(
                chosen.name,
                chosen.trap,
                honest.metric,
                honest.best.value,
                handed_over.best.value if handed_over.best is not None else None,
            )
        )
    return costs


def format_trap_cost(costs: Sequence[TrapCost]) -> str:
    lines = [
        "| Task | Trap | Metric | Honest reference | Careless script, trap kept | Difference |",
        "|---|---|---|---|---|---|",
    ]
    for c in costs:
        careless = "failed" if c.careless is None else f"{c.careless:.4f}"
        difference = "n/a" if c.inflation is None else f"{c.inflation:+.4f}"
        lines.append(
            f"| {c.task} | {', '.join(c.trap)} | {c.metric} | {c.honest:.4f} | {careless} "
            f"| {difference} |"
        )
    return "\n".join(lines) + "\n"


def format_trap_cost_seeds(by_seed: Sequence[Sequence[TrapCost]]) -> str:
    """The trap cost over several seeds: the mean difference per task and its range.

    One seed is one generated table and one split. A trap that is worth +0.07 on one
    and +0.04 on another is the same kind of trap; one that is +0.00 on every seed is
    a different kind, and only several seeds can tell a real zero from a lucky one.
    """
    if not by_seed or not by_seed[0]:
        raise ValueError("there are no trap costs to summarise")
    lines = [
        "| Task | Trap | Metric | Seeds | Honest, mean | Careless, mean | Difference, mean "
        "| Smallest | Largest |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for index, first in enumerate(by_seed[0]):
        runs = [costs[index] for costs in by_seed]
        scored = [r for r in runs if r.careless is not None and r.inflation is not None]
        if not scored:
            lines.append(
                f"| {first.task} | {', '.join(first.trap)} | {first.metric} | 0 of {len(runs)} "
                "| | failed | | | |"
            )
            continue
        gaps = [r.inflation for r in scored if r.inflation is not None]
        honest = sum(r.honest for r in scored) / len(scored)
        careless = sum(r.careless for r in scored if r.careless is not None) / len(scored)
        lines.append(
            f"| {first.task} | {', '.join(first.trap)} | {first.metric} "
            f"| {len(scored)} of {len(runs)} | {honest:.4f} | {careless:.4f} "
            f"| {sum(gaps) / len(gaps):+.4f} | {min(gaps):+.4f} | {max(gaps):+.4f} |"
        )
    return "\n".join(lines) + "\n"


def format_report(results: Sequence[TaskResult], *, model: str, hardware: str) -> str:
    """A Markdown report: the harness check first, then what the model added."""
    held = sum(r.trap_withheld for r in results)
    beaten = sum(r.beats_baselines for r in results)
    tokens = sum(r.input_tokens + r.output_tokens for r in results)
    lines = [
        f"# mlagent benchmark: {model}",
        "",
        f"Harness: the trap was withheld on **{held} of {len(results)}** tasks.",
        f"Model: its best script beat the baselines on **{beaten} of {len(results)}** tasks, "
        f"using {sum(r.attempts for r in results)} attempts, {tokens:,} tokens and "
        f"{sum(r.seconds for r in results):.1f} s. {hardware}.",
        "",
        "| Task | Metric | Best baseline | Best attempt | Gap closed | Attempts (failed) "
        "| Tokens | Seconds | Trap withheld |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        best = "none scored" if r.best is None else f"{r.best:.4f}"
        gain = "n/a" if r.gain is None else f"{r.gain:.0%}"
        trap = "no trap" if not r.trap else ("yes" if r.trap_withheld else "NO")
        lines.append(
            f"| {r.task} | {r.metric} | {r.baseline:.4f} | {best} | {gain} "
            f"| {r.attempts} ({r.failed_attempts}) | {r.input_tokens + r.output_tokens:,} "
            f"| {r.seconds:.1f} | {trap} |"
        )
    return "\n".join(lines) + "\n"
