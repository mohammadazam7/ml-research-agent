# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-29

First stable release: profiling, evaluation planning, leakage checks, baselines, the
sandboxed runner, the agent loop, the benchmark and the run reports. The `mlagent`
command-line options and the summary file format follow semantic versioning from here.

### Added
- `mlagent report A B C` shows each run's 95% bootstrap interval next to its best score.
- The report says whether the strongest baseline lies inside the best score's bootstrap
  interval.
- A 95% bootstrap interval for the best score over the held-out rows, computed by the
  judge, saved in the summary and stated in the report.
- `mlagent report` gives the range and median of the scored attempts, as an upper bound
  on how much of the best score could be selection luck.
- `mlagent report` lists the attempts that were not scored with the reason each was
  lost.
- `mlagent bench --trap-cost --seeds N`: the trap cost over several seeds, with its
  mean and range.
- `mlagent report` with several run folders prints a comparison table, each run
  against its own strongest baseline.
- `mlagent report`: a Markdown report of a finished run, read from the run folder. Runs
  now also write `summary.json` (split, withheld columns, baselines, attempts).
- `mlagent bench --trap-cost`: scores a careless script with each trap column
  deliberately kept, next to the honest reference, to show what withholding is worth.
- `mlagent bench`: three tabular tasks with planted traps, a report that separates the
  harness check (traps withheld) from what the model added, and `--reference` to run
  hand-written scripts that must beat the baselines on every task.
- The agent loop and `mlagent run`: a model proposes experiment scripts, the runner
  executes them and the judge scores them, within a budget of experiments and tokens.
- The judge: scripts receive a file with the test answers removed and write
  predictions; the core computes the metric. Columns flagged by the leakage checks are
  withheld from scripts and baselines unless kept with `--keep`.
- Model providers: a scripted one for tests and an OpenAI-compatible client configured
  from `MLAGENT_BASE_URL`, `MLAGENT_MODEL` and `MLAGENT_API_KEY`.
- The runner can copy named output files out of a run and accept a clean exit without
  `metrics.json` when the caller scores the run.
- Experiment runner: each script runs in a fresh directory with `python -I`, an
  environment holding only `PATH` and the data path, and wall-clock, CPU and memory
  limits; every run goes to an append-only JSON-lines log with hashes of the script
  and data, its status, time and metrics.
- Calibration and slice reports: reliability bins, expected calibration error and
  Brier score; the metric per value of chosen columns, flagging slices of 30 or more
  rows that are more than 0.05 worse than overall.
- Baselines scored with the plan's metric: a prior that ignores the features and a
  ridge model on the usable columns, with every fill value and scale taken from the
  training rows. ROC AUC, average precision, macro F1 and MAE are implemented here and
  agree with scikit-learn to 1e-15 on random scores with ties.
- Project foundation: package layout, CI, contribution and security guides, design doc
  and roadmap.

### Fixed
- `--out` creates the report's folder if it does not exist, instead of failing.
- `--timeout` raises the CPU-time limit with it, so a busy script given a long timeout is
  no longer stopped after five minutes; limits of zero or below are refused.
