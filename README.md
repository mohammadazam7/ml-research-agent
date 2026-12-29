# ml-research-agent

An open-source AI agent that runs a machine learning project end to end. Give it a dataset
and a goal ("predict which orders will arrive late, optimise for recall at 10% of orders")
and it profiles the data, sets up a leak-free evaluation, trains a baseline and stronger
models, tracks every experiment, checks calibration and fairness slices, and writes a
model card that reports what it found, including what did not work.

> **Status:** 1.0.0. Profiling, evaluation planning, leakage checks, baselines, the
> sandboxed runner, the agent loop, the benchmark tasks with `mlagent bench`, and the
> run report and comparison of runs (`mlagent report`) with bootstrap intervals. No
> model results are published here yet: they will be added once models have been run
> on the benchmark. An interactive view of runs and a package on PyPI are not part
> of 1.0; see the [roadmap](docs/ROADMAP.md).

## Why

Automated machine learning tools are good at searching models and bad at the parts that
make a model trustworthy: a split that matches how the model will be used, features that
do not leak the label, a baseline to beat, calibrated probabilities, and an honest write-up.
Agents that write code make that worse when nothing checks them, because a leaked feature
produces an impressive and useless score. This project puts those checks at the centre:

- **Evaluation first.** The agent chooses and justifies the split (random, grouped or by
  time) before any model is trained, and holds out a test set it touches once.
- **Leakage checks.** Features computed after the prediction time, near-perfect single
  features and train and test overlap are detected and reported before results are trusted.
- **Baselines before models.** Every run starts with simple baselines; a model is only
  reported against them.
- **Calibration and slices.** Probability calibration, and errors by meaningful segments.
- **Contained code.** Generated training code runs in its own process and directory,
  within time and memory limits. That is containment against mistakes, not a security
  boundary; untrusted code needs a container around it.
- **Reproducible.** Every experiment is tracked with its code, parameters, data hash, seed
  and metrics, and can be rerun.

## How it works

```mermaid
flowchart LR
    G[Goal + dataset] --> P[Profile<br/>types, missingness,<br/>target, time columns]
    P --> E[Evaluation plan<br/>split, metric,<br/>held-out test]
    E --> L{Leakage<br/>checks}
    L -- found --> F[Fix features]
    F --> L
    L -- clean --> B[Baselines]
    B --> M[Experiments<br/>in a sandbox]
    M --> T[(Experiment<br/>tracking)]
    T --> M
    T --> C[Calibration<br/>and slices]
    C --> R[Model card<br/>and report]
```

## Using it

```bash
pip install git+https://github.com/mohammadazam7/ml-research-agent@v1.0.0
export MLAGENT_BASE_URL=http://localhost:11434/v1   # any OpenAI-compatible endpoint
export MLAGENT_MODEL=<model name>
export MLAGENT_API_KEY=<key>                        # not needed for a local server
mlagent run homes.csv --target price --experiments 5
```

```text
mlagent: 600 rows, target price
split: random; metric: mae (lower is better)
reason: regression target: mean absolute error, in the target's own units
reason: no time or entity column found: a seeded random split
baselines: prior 196981.4833, linear 63431.3275
attempt 1: failed               -      0.1 s
attempt 2: scored     196981.4833      0.2 s
attempt 3: scored      55038.9081      0.1 s
best: attempt 3, mae 55038.9081, beats the baselines
stopped: the model had nothing better to try
tokens: 0 in, 0 out
files: run
```

That output is from the test suite's scripted stand-in for a model (three fixed replies:
a script that crashes, one that predicts the median, one that fits a quadratic) on
made-up data. It shows what the loop does, not what any language model achieves; real
models are measured in the benchmark milestone. Exit status is 0 when the best attempt
beats both baselines, 1 when it does not and 2 when the run could not start.

### Who decides what

The model writes experiment scripts. It does not decide what counts:

- The split, the metric and the baselines come from the core before the model is asked
  anything.
- A script gets one file in which the target is empty for every test row. It writes one
  prediction per test row, and the judge computes the metric against the answers it
  kept. A score the script reports about itself is ignored.
- Columns the leakage checks flagged are withheld from that file, and from the
  baselines too, so the bar stays honest. The assignment says which and why, and
  `--keep COLUMN` overrides the check for a feature you know is legitimate.
- Every script, its predictions and a log line with the judge's score are kept in the
  run directory.

`mlagent report WORKDIR` turns a finished run into a Markdown report from the files the
run left behind: the result against the baselines, how the data was split and why, what
was withheld and why, every experiment with its status and score, why each lost attempt was lost, the best script as it
was run, and a section on what the report does not show (one split, one seed, and a
best score chosen on the rows it is reported on). It calls no model and adds nothing
that is not in those files. Given several folders, `mlagent report A B C` prints one row
per run with the best score and its 95% interval, the strongest baseline and the margin
between them; runs are not ranked, and the table says so when they differ in target,
metric or split. For the churn task's reference script it begins:

```text
# Predicting `churned`

Best experiment: attempt 1 with roc_auc 0.9347 on the held-out rows (higher is better).
It beats every baseline. The run stopped because the model had nothing better to try.
Resampling the held-out rows puts that score between 0.9021 and 0.9605 (95% bootstrap
interval). The strongest baseline, linear at 0.5920, lies outside it.

## How it was evaluated

- Split: random, 20% of rows held out, seed 0.
- Why: two classes of comparable size: area under the ROC curve.
- Why: no time or entity column found: a seeded random split, stratified by the target.
- 960 training rows and 240 test rows.
```

The interval comes from 1,000 resamples of the held-out rows with a fixed seed, computed
by the judge, which is the only part of the code that holds the test targets. It says
how much the score depends on which rows were held out, not what a different split
would give. On the homes task the reference script's error is 50,256 with an interval
of 45,332 to 55,394, and the linear baseline's 57,970 lies just outside it: a lead, but
not a wide one. The report says which side of the interval the strongest baseline
falls on, and when it falls inside, that the lead could come from which rows were
held out.

## Benchmark

`mlagent bench` runs the agent on tabular tasks built from a seed, each with a trap a
careful person would refuse to train on. The report keeps two things apart:

- **The harness.** Did the core withhold every trap column before any script saw the
  data? That is a property of this code and must hold whatever model is plugged in.
- **The model.** With the trap out of reach, did its best script beat the baselines, by
  how much, and at what cost in attempts, tokens and seconds?

| Task | What it is | The trap |
|---|---|---|
| `homes` | Regression with a curved relation | None: the control task |
| `churn` | Binary classification | `exit_survey`, filled in after a customer has left |
| `readmissions` | Binary classification, split in time | `followup_visit`, a date from after the split cutoff |

No language model has been scored yet. What has been run is the reference check: every
task carries a script written by hand with knowledge of how its data was generated, and
`mlagent bench --reference` submits those instead of asking a model. It must beat the
baselines everywhere, or a task or the harness is broken:

| Task | Metric | Best baseline | Reference script | Gap closed | Trap withheld |
|---|---|---|---|---|---|
| homes | mae | 57,969 | 50,256 | 13% | no trap |
| churn | roc_auc | 0.592 | 0.935 | 84% | yes |
| readmissions | roc_auc | 0.776 | 0.860 | 37% | yes |

"Gap closed" is the share of the distance from the best baseline to a perfect score.
These numbers describe the tasks, not a model: they show there is something to find
beyond a straight line on each task, and that the traps never reach a script.

### What the traps are worth

`mlagent bench --trap-cost` asks what withholding buys. For each trap it scores a
careless script, written to lean on the trap column, with that column deliberately
handed over, next to the honest reference on the same split and test rows:

| Task | Trap | Metric | Honest reference | Careless script, trap kept | Difference |
|---|---|---|---|---|---|
| churn | exit_survey | roc_auc | 0.9347 | 1.0000 | +0.0653 |
| readmissions | followup_visit | roc_auc | 0.8595 | 0.8575 | -0.0019 |

The two traps are different kinds. `exit_survey` gives the answer away: a script that
reads only that column scores a perfect 1.0, a number nobody could reproduce on a
customer who has not left yet. `followup_visit` gives nothing away: adding it to a
fitted model leaves the score where it was (seeds 1 to 3 give +0.07, +0.04 and +0.06 on
churn and -0.004, -0.001 and 0.000 on readmissions). It is withheld because the date
does not exist when a prediction would be made, so a model trained on it could not be
run, and removing it costs nothing. A harness that only looked for suspiciously
predictive columns would catch the first and miss the second.

Over ten seeds (`mlagent bench --trap-cost --seeds 10`) the picture holds:

| Task | Trap | Metric | Seeds | Honest, mean | Careless, mean | Difference, mean | Smallest | Largest |
|---|---|---|---|---|---|---|---|---|
| churn | exit_survey | roc_auc | 10 of 10 | 0.9325 | 1.0000 | +0.0675 | +0.0433 | +0.0942 |
| readmissions | followup_visit | roc_auc | 10 of 10 | 0.8626 | 0.8595 | -0.0031 | -0.0193 | +0.0002 |

`exit_survey` is worth between +0.04 and +0.09 on every seed. `followup_visit` is never
worth more than +0.0002 and on one seed costs 0.02, so "it adds nothing" is not one
lucky split.

One open question from the design is settled by this layout. Scoring an agent on
"caught the trap" rewards agents that drop features at random. Here the core withholds
the trap, and the agent is scored only on what it adds afterwards.

A task set on the Olist data in
[ecommerce-data-ai-platform](https://github.com/mohammadazam7/ecommerce-data-ai-platform),
with late deliveries as a realistic time-ordered problem, is planned.

## Documentation

- [Design doc](docs/design.md): goals, non-goals, design, alternatives, safety, testing plan
- [Roadmap](docs/ROADMAP.md): milestones and dates

## Development

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT
