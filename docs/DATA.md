# Data and Reproducibility

## Upstream datasets

- QASPER: https://allenai.org/data/qasper
- SciFact: https://github.com/allenai/scifact

Original source downloads:

- https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz
- https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz

Consult upstream licensing terms before using or
redistributing the source datasets.

## Benchmark construction

The original benchmark contains 40 base questions and
120 evidence-conditioned cases.

Each question has three conditions:

- Sufficient: supporting evidence and a distractor.
- Insufficient: distractors without adequate support.
- Conflicting: supporting evidence and a synthetic contradiction.

The development split contains 30 cases.
The held-out evaluation contains 90 cases.
The sensitivity analysis contains 60 unflagged cases.

The original training artifact contains 300 records.

## Public artifacts

The public release includes redacted numerical prediction
records, case metadata, aggregate results, saved statistical
trials, numerical semantic annotations, frozen configuration,
and six original fictional demonstration cases.

Original scientific passages, unredacted generated answers,
training examples and free-text review notes are excluded.

Public numerical artifacts: results/public_numerical_data/

Fictional examples: demo/sample_inputs.json

## Numerical reproduction

~~~bash
python -m experiments.analyze_results --results-dir results/public_numerical_data
python -m experiments.analyze_matched_coverage
~~~

The public artifacts support numerical reproduction,
but not independent semantic re-adjudication.

## Original benchmark access

Authorized users who already possess the original benchmark
can restore it at data/evidenceshift_benchmark.json.

Expected benchmark SHA-256:

58284778f6870c514c4a08bcbc813b4927c0d724292e8bfc75f0214c4551bc70

Expected trained adapter SHA-256:

0b4f4f726548b54d49e0a89fe8cbe0d7cc7567e85fca569e2b5a171c077ac14b

Users requiring the original artifact may contact the
repository author through GitHub to discuss permitted access.

Availability is not guaranteed.

Downloading the upstream datasets alone does not reconstruct
the exact curated benchmark. Exact reconstruction from
public preprocessing instructions has not been established.

## Live evaluation

~~~bash
python -m experiments.run_evaluation --dry-run
python -m experiments.run_evaluation --limit 3
python -m experiments.run_evaluation
~~~

These commands require the original authorized benchmark.

## Distribution limitations

Scientific text is excluded as a precaution against
unresolved redistribution rights.

This is not a legal determination that all remaining
artifacts are independently cleared.

Qwen-derived artifacts remain subject to the included
upstream research license and notice.
