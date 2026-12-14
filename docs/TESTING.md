# Software Testing

## Original implementation

The original implementation was tested using unit tests,
mocked integration tests, concurrency tests, input validation,
GPU inference and local Gradio API integration.

Reports are retained in results/software_testing/.

Original reports describe the original research environment,
not a fresh public installation.

## Public verification

- Six validated fictional input cases.
- Independent CLI example listing.
- Public application initialization with mocked model loading.
- Gradio interface construction and local HTTP startup.
- Actual live inference on all six fictional cases.
- Shared Standard RAG candidates for all six V4 comparisons.
- Numerical and statistical reproduction.

The live inference test reused loaded models and verified
identical shared source checksums.

## Observed failure

V4 produced INVALID for demo_plant_conflicting.

The expected action was ABSTAIN.

This failure is preserved in the demonstration results.

## Repeatable commands

~~~bash
python -m unittest discover -s tests -v
python -m tests.smoke_test_app
python -m demo.run_example --list
python -m experiments.analyze_results --results-dir results/public_numerical_data
python -m experiments.analyze_matched_coverage
~~~

## Verification boundaries

An isolated clean installation, fresh public GPU CLI launch,
live public Gradio prediction endpoint, browser rendering,
complete 90-case GPU regeneration and independent semantic
re-adjudication have not been established.
