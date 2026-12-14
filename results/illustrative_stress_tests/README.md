# Illustrative Stress Tests

These examples were created after the original research evaluation.

They are fictional examples designed to illustrate evidence-grounding
challenges in scientific question answering.

They are not part of the original 90-case held-out evaluation and
should not be interpreted as an independent research benchmark.

The expected actions were specified before inference.

All twelve cases and all thirty-six system predictions are retained,
including incorrect actions and unsuccessful verification decisions.

The original trained generator, verifier adapter, prompts and shared
inference implementation were used without retraining.

Action accuracy measures agreement with the expected ANSWER or ABSTAIN
decision. It does not establish independently adjudicated semantic
answer or citation correctness.

The successful population-conflicting example was selected for the
demonstration after inspecting the complete stress-test results.

The original research results remain separate and unchanged.

## Files

- stress_test_cases.json: All twelve fictional stress-test inputs.
- stress_test_results.json: Complete live comparison outputs.
- stress_test_summary.json: Calculated metrics and execution metadata.
- action_comparison.csv: Per-case action comparison.
- system_statistics.csv: Aggregate action and latency statistics.

## Implementation

Tested implementation commit: a69403f.

Execution environment: Google Colab with a Tesla T4 GPU.

The expanded public demonstration combines the original six fictional
examples with these twelve additional examples.
