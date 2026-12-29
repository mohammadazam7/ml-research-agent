# Roadmap

v1.0.0 released Dec 29, 2026. Each milestone ended with a pull request and a changelog
entry.

- [x] **M0 (Nov 9): foundation.** Repository, CI, design doc, roadmap.
- [x] **M1 (Nov 13 to 24): runner and checks without a language model.** Dataset profiling,
  evaluation planning (random, grouped and time-based splits), leakage checks, baselines,
  a sandboxed experiment runner with tracking, calibration and slice reports. Fully
  deterministic and tested, so the agent builds on parts that are already trusted.
- [x] **M2 (Nov 27): the agent.** Model-provider interface (hosted APIs and any
  OpenAI-compatible local endpoint) with a scripted provider for tests, the plan, run,
  inspect and revise loop with a budget, and `mlagent run`.
- [x] **M3 (Dec 9 to 22): the benchmark.** Tabular tasks with leakage traps, scoring
  against baselines, cost and time per task, `mlagent bench`.
- [x] **M4 (Dec 23 to 28): reports.** The Markdown report of a run and `mlagent report`
  comparing runs, with bootstrap intervals and whether the best baseline is within
  the best score's interval.
- [x] **M5 (Dec 29): v1.0.** The 1.0.0 release.

After 1.0, not scheduled: published benchmark results for several models, an
interactive view of runs, a package on PyPI and a demo video.
