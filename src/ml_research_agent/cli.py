"""``mlagent``: run the agent on one table, or on the benchmark tasks."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.feather as feather
import pyarrow.parquet as parquet

from ml_research_agent.agent import AgentError, Budget, Result, run_agent
from ml_research_agent.benchmark import (
    TASKS,
    Task,
    format_report,
    format_trap_cost,
    format_trap_cost_seeds,
    reference_provider,
    run_benchmark,
    task,
    trap_cost,
)
from ml_research_agent.providers import (
    OpenAICompatibleProvider,
    Provider,
    ProviderError,
    config_from_env,
)
from ml_research_agent.report import compare, render
from ml_research_agent.runner import Limits

EXIT_BEATS_BASELINES = 0
EXIT_NO_BETTER = 1
EXIT_COULD_NOT_RUN = 2


def _write(path: Path, text: str) -> None:
    """Write a report, creating its folder first: ``--out reports/run.md`` should not fail
    because ``reports`` does not exist yet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def read_table(path: Path) -> pa.Table:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pacsv.read_csv(path)
    if suffix == ".parquet":
        return parquet.read_table(path)
    if suffix in (".feather", ".arrow"):
        return feather.read_table(str(path))
    raise ValueError(f"cannot read {path.name}: expected a .csv, .parquet or .feather file")


def summary(result: Result, workdir: Path) -> str:
    direction = "higher" if result.baselines[0].higher_is_better else "lower"
    lines = [
        f"split: {result.plan.strategy.value}; metric: {result.metric} ({direction} is better)",
    ]
    lines += [f"reason: {reason}" for reason in result.plan.reasons]
    lines += [f"withheld: {w.column} ({w.reason})" for w in result.withheld]
    lines.append("baselines: " + ", ".join(f"{s.baseline} {s.value:.4f}" for s in result.baselines))
    for attempt in result.attempts:
        score = "-" if attempt.value is None else f"{attempt.value:.4f}"
        lines.append(
            f"attempt {attempt.number}: {attempt.status:<9} {score:>12} {attempt.seconds:8.1f} s"
        )
    if result.best is None or result.best.value is None:
        lines.append("best: no attempt produced predictions that could be scored")
    else:
        verdict = "beats the baselines" if result.beats_baselines else "does not beat the baselines"
        score = f"{result.metric} {result.best.value:.4f}"
        lines.append(f"best: attempt {result.best.number}, {score}, {verdict}")
    lines.append(f"stopped: {result.stopped}")
    lines.append(f"tokens: {result.input_tokens} in, {result.output_tokens} out")
    lines.append(f"files: {workdir}")
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlagent",
        description="An agent that writes experiment scripts; the core runs and judges them.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="write the report of a finished run")
    report.add_argument(
        "workdir",
        type=Path,
        nargs="+",
        help="the working folder of 'mlagent run'; several folders give a comparison table",
    )
    report.add_argument("--out", type=Path, help="write the Markdown here instead of printing it")

    run = commands.add_parser("run", help="run the agent on one table")
    run.add_argument("data", type=Path, help="a .csv, .parquet or .feather file")
    run.add_argument("--target", required=True, help="the column to predict")
    run.add_argument("--workdir", type=Path, default=Path("mlagent-run"))
    run.add_argument("--experiments", type=int, default=5, help="scripts the model may try")
    run.add_argument("--tokens", type=int, default=None, help="token budget for the whole run")
    run.add_argument("--timeout", type=float, default=300.0, help="seconds per script")
    run.add_argument(
        "--keep",
        action="append",
        default=[],
        metavar="COLUMN",
        help="never withhold this column, even if a leakage check flags it (repeatable)",
    )
    bench = commands.add_parser("bench", help="run the benchmark tasks and print a report")
    bench.add_argument(
        "--reference",
        action="store_true",
        help="submit each task's hand-written script instead of asking a model; checks the "
        "tasks and the harness",
    )
    bench.add_argument(
        "--trap-cost",
        action="store_true",
        help="no model: score a careless script with each trap column deliberately kept, "
        "next to the honest reference",
    )
    bench.add_argument(
        "--seeds",
        type=int,
        default=1,
        help="with --trap-cost: repeat over this many seeds, starting at --seed, and "
        "report the mean and range",
    )
    bench.add_argument(
        "--task",
        action="append",
        default=[],
        choices=[t.name for t in TASKS],
        help="run only this task (repeatable)",
    )
    bench.add_argument("--workdir", type=Path, default=Path("mlagent-bench"))
    bench.add_argument("--experiments", type=int, default=5, help="scripts per task")
    bench.add_argument("--tokens", type=int, default=None, help="token budget per task")
    bench.add_argument("--timeout", type=float, default=300.0, help="seconds per script")
    bench.add_argument("--seed", type=int, default=0, help="seed the task data is built from")
    bench.add_argument("--out", type=Path, help="write the Markdown report here")
    bench.add_argument("--hardware", default="Hardware not stated")
    return parser


def _bench(args: argparse.Namespace, provider: Provider | None, env: Mapping[str, str]) -> int:
    tasks = [task(name) for name in args.task] or list(TASKS)
    if args.trap_cost:
        limits = Limits(wall_seconds=args.timeout)
        if args.seeds > 1:
            report = format_trap_cost_seeds(
                [
                    trap_cost(args.workdir / f"seed-{seed}", tasks=tasks, limits=limits, seed=seed)
                    for seed in range(args.seed, args.seed + args.seeds)
                ]
            )
        else:
            report = format_trap_cost(
                trap_cost(args.workdir, tasks=tasks, limits=limits, seed=args.seed)
            )
        print(report, end="")
        if args.out is not None:
            _write(args.out, report)
        return 0
    provider_for: Callable[[Task], Provider]
    if args.reference:
        model, provider_for = "reference scripts", reference_provider
    else:
        model = "injected provider"
        shared = provider
        if shared is None:
            config = config_from_env(env)
            model, shared = config.model, OpenAICompatibleProvider(config)
        chosen = shared

        def provider_for(_task: Task) -> Provider:
            return chosen

    results = run_benchmark(
        provider_for,
        args.workdir,
        tasks=tasks,
        budget=Budget(experiments=args.experiments, tokens=args.tokens),
        limits=Limits(wall_seconds=args.timeout),
        seed=args.seed,
    )
    report = format_report(results, model=model, hardware=args.hardware)
    print(report, end="")
    if args.out is not None:
        _write(args.out, report)
    # The exit status is about the harness: a trap that reached a script is a failure of
    # this code, whatever the model did.
    return 0 if all(r.trap_withheld for r in results) else 1


def main(
    argv: Sequence[str] | None = None,
    *,
    provider: Provider | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "bench":
            return _bench(args, provider, env or os.environ)
        if args.command == "report":
            text = render(args.workdir[0]) if len(args.workdir) == 1 else compare(args.workdir)
            if args.out is None:
                print(text, end="")
            else:
                _write(args.out, text)
                print(f"report written to {args.out}")
            return 0
        table = read_table(args.data)
        model = provider or OpenAICompatibleProvider(config_from_env(env or os.environ))
        result = run_agent(
            table,
            args.target,
            model,
            workdir=args.workdir,
            budget=Budget(experiments=args.experiments, tokens=args.tokens),
            limits=Limits(wall_seconds=args.timeout),
            keep=args.keep,
        )
    # ValueError covers unreadable files and the profile, plan and baseline errors.
    except (OSError, ValueError, AgentError, ProviderError) as error:
        print(f"mlagent: {error}", file=sys.stderr)
        return EXIT_COULD_NOT_RUN
    print(f"mlagent: {table.num_rows} rows, target {args.target}")
    print(summary(result, args.workdir))
    return EXIT_BEATS_BASELINES if result.beats_baselines else EXIT_NO_BETTER


if __name__ == "__main__":
    raise SystemExit(main())
