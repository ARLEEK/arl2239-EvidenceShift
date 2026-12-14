# Software Testing

## Original implementation

The original implementation was tested using unit tests,
mocked integration tests, concurrency tests, input validation,
GPU inference and local Gradio API integration.

Reports are retained in results/software_testing/.

Original reports describe the original research environment,
not a fresh public installation.

## Original six-case public verification

- Six validated fictional input cases.
- Independent CLI example listing.
- Public application initialization with mocked model loading.
- Gradio interface construction and local HTTP startup.
- Actual live inference on all six fictional cases.
- Shared Standard RAG candidates for all six V4 comparisons.
- Numerical and statistical reproduction.

The live inference test reused loaded models and verified
identical shared source checksums.


## Independent public release verification

Verification date: December 13, 2026 (New York local date).

Tested implementation commit: `a69403f`.

The public repository was cloned into a separate local
directory and tested in a fresh virtual environment.

### Independent CPU environment

| Component | Tested version |
|---|---|
| Platform | macOS ARM64 |
| Python | 3.12.4 |
| PyTorch | 2.14.1 |
| Gradio | 6.33.0 |
| Transformers | 5.24.1 |
| Accelerate | 1.16.0 |
| PEFT | 0.22.0 |
| Sentence Transformers | 5.7.0 |
| Safetensors | 0.8.0 |
| Hugging Face Hub | 1.33.0 |
| Jupyter | 1.1.1 |
| IPykernel | 7.4.0 |

CUDA was unavailable on this machine.

### Independent verification results


| Independent verification | Result |
|---|---|
| Public GitHub clone | Passed |
| Clean macOS ARM64 environment | Passed |
| Python version | 3.12.4 |
| Numerical reproduction | 27/27 checks passed |
| Statistical reproduction | 20/20 checks passed |
| Annotation mapping | 82/82 records verified |
| Analysis notebook execution | Passed |
| Software unit tests | 19/19 passed |
| Mocked Gradio HTTP startup | Passed |
| Gradio client connectivity | Passed |
| Final dependency compatibility | No broken requirements |
| Repository integrity | Clean working directory |
| Fresh Colab T4 environment | Verified |
| Independent Colab GitHub clone | Passed |
| Fresh Colab GPU dependency installation | Passed |
| Colab software unit tests | Passed |
| Colab mocked application smoke test | Passed |
| Standalone public GPU CLI inference | Passed |
| Standalone live Gradio HTTP startup | Passed |
| Live Gradio client connectivity | Passed |
| Original browser demonstration | 6/6 comparisons completed |
| Additional notebook stress tests | 12/12 comparisons completed |
Additional verified application and analysis details from
the original six-case public release:

| Verification | Result |
|---|---|
| Unique annotated cases | 41 |
| Public question groups | 2 |
| Public demonstration cases | 6 |
| Interface components | 32 |
| Interface dependencies | 3 |
| Application server shutdown | Passed |
| Analysis notebook execution via nbconvert | Passed |

The numerical and statistical scripts reproduced the
saved results without modifying the original artifacts.

### Installation issues discovered

The initial unit test execution failed with:

~~~text
ModuleNotFoundError: No module named 'torch'
~~~

The analysis requirements do not install PyTorch.

Installing PyTorch 2.14.1 resolved this error.
All 19 unit tests subsequently passed.

The initial Gradio smoke test failed with:

~~~text
ModuleNotFoundError: No module named 'transformers'
~~~

The application imports model-related modules even when
model initialization is mocked.

Installing the additional model-related dependencies
documented in TUTORIAL.md resolved this error.

The mocked application smoke test subsequently passed.

No source code changes were necessary.

The final pip check reported no broken requirements.

### Independent GPU environment

A separate Colab runtime was verified with:

- Python 3.13.18.
- PyTorch 2.14.1+cu130.
- CUDA availability.
- Tesla T4 with 14.56 GiB of device memory.

The public repository was cloned successfully without
mounting Google Drive.

The commit matched a69403f and the working directory
was clean.

Fresh GPU dependency installation and live inference
were subsequently completed successfully.

The independent Colab verification passed all nine stages:

1. Public repository download.
2. Requirements installation.
3. CUDA availability.
4. Public software unit tests.
5. Public application smoke test.
6. Standalone live CLI execution.
7. Live Gradio HTTP startup.
8. Live Gradio client connectivity.
9. Repository integrity verification.

Total verification time was 246.47 seconds, including setup
and application startup.

The standalone application was launched with:

~~~bash
python -u -m demo.app --share
~~~

No Google Drive mount, private benchmark, source modification
or verifier retraining was required.

The live Gradio client exposed three named endpoints.
Client connectivity and browser-based prediction were tested
separately.

A direct programmatic prediction through the Gradio client
was not independently exercised during this verification.

### Independent browser demonstration

All six original public cases completed live browser inference
without application execution errors.

| Case | Standard RAG | Prompted RAG | V4 | Total comparison |
|---|---:|---:|---:|---:|
| Plant sufficient | 1.57 s | 1.49 s | 6.82 s | 8.32 s |
| Plant insufficient | 1.15 s | 1.36 s | 8.41 s | 9.78 s |
| Plant conflicting | 1.37 s | 1.16 s | 7.94 s | 9.11 s |
| Material sufficient | 1.33 s | 1.32 s | 7.58 s | 8.91 s |
| Material insufficient | 1.28 s | 1.19 s | 8.29 s | 9.49 s |
| Material conflicting | 1.33 s | 1.42 s | 8.22 s | 9.66 s |

These timings were recorded from the browser interface and
are rounded to two decimal places.

Standard RAG and Prompted RAG produced valid outputs with
the expected action on all six cases. V4 produced valid
outputs with the expected action on five cases.

The remaining V4 response was invalid, not a successful
abstention. The application completed the comparison and
displayed the invalid-output status.

V4 includes the shared Standard RAG candidate generation.
The total comparison time therefore should not be calculated
by adding all three displayed system latencies.

### Additional illustrative stress tests

The expanded public demonstration contains eighteen fictional
cases across six question groups. Each question has sufficient,
insufficient and conflicting evidence conditions.

The original six demonstration cases are preserved. Twelve
additional cases were created after the original research
evaluation to illustrate evidence-grounding challenges.

All twelve additional cases were evaluated using the original
generator, trained verifier adapter, prompts and shared inference
implementation without retraining.

| System | Correct actions | Action accuracy | Valid outputs | Inappropriate answers | Mean latency |
|---|---:|---:|---:|---:|---:|
| Standard RAG | 9/12 | 75.00% | 12/12 | 3 | 1.3093 s |
| Prompted RAG | 6/12 | 50.00% | 12/12 | 6 | 1.3036 s |
| EvidenceShift V4 | 10/12 | 83.33% | 12/12 | 2 | 6.8714 s |

All twelve comparisons completed without execution errors.
Total comparison time was 98.2757 seconds, excluding model
initialization. Peak allocated GPU memory was 7.8914 GiB.

V4 latency includes the shared Standard RAG candidate generation
and the additional verification stage.

In the conflicting population example, both baseline systems
answered Treatment B despite contradictory evidence. V4 detected
the conflicting evidence and rejected the original candidate.

V4 did not resolve every conflict. It incorrectly answered the
conflicting enzyme and causality examples.

These results are illustrative, not an independent research
benchmark. The population example was selected for the
demonstration after inspecting the complete stress-test results.

Action accuracy measures agreement with the expected ANSWER or
ABSTAIN action. Structural validity does not establish semantic
answer or citation correctness.

All additional inputs, predictions, failures and calculated
statistics are preserved separately from the original research
evaluation.

The complete additional results are available in
[illustrative_stress_tests](../results/illustrative_stress_tests/).

Across the original six browser comparisons and the twelve
additional notebook comparisons, all eighteen comparisons
completed without execution errors.

Software execution reliability, structural response validity
and expected-action correctness are distinct measurements.

### Expanded application smoke test

The public smoke test has been updated to require six question
groups and eighteen demonstration cases.

It validates every case, checks that each question contains
all three evidence conditions, and verifies application
initialization, HTTP startup and Gradio client connectivity
using mocked model initialization.

The expanded smoke test writes a separate report so that
the original six-case verification report remains unchanged.

A fresh standalone GPU launch of the expanded release passed
independent Colab verification.

## Observed failure

V4 produced INVALID for demo_plant_conflicting.

The expected action was ABSTAIN.

This failure is preserved in the demonstration results.

## Repeatable commands

Install the appropriate CPU testing or GPU application
dependencies described in TUTORIAL.md before executing
the software tests.

~~~bash
python -m unittest discover -s tests -v
python -m tests.smoke_test_app
python -m demo.run_example --list
python -m experiments.analyze_results --results-dir results/public_numerical_data
python -m experiments.analyze_matched_coverage
~~~

## Verification boundaries

Independent clean CPU installation, numerical analysis,
statistical analysis, notebook execution, unit tests
and mocked application testing have been established.

Independent GPU installation, standalone CLI inference,
live application startup and browser-based inference have
also been established for the original public release.

The following remain unverified independently:

- Direct programmatic prediction through the Gradio client
  in the independent Colab verification.
- Complete 90-case GPU regeneration.
- Independent semantic re-adjudication.

The additional fictional examples are not an independent
held-out research benchmark.

The mocked Gradio smoke test establishes application
wiring and HTTP connectivity, not actual model inference.


## Final expanded release GPU verification

The expanded release candidate was independently tested in a
fresh Google Colab CUDA environment without mounting Google Drive
or reusing previously initialized notebook models.

| Verification stage | Result |
|---|---|
| CUDA environment | Passed |
| Release candidate integrity | Passed |
| GPU dependency installation | Passed |
| Software unit tests | 19/19 passed |
| Expanded application smoke test | Passed |
| Expanded CLI listing | Passed |
| Standalone GPU inference: population conflicting | Passed |
| Standalone live Gradio HTTP startup | Passed |
| Live Gradio client connectivity | Passed |
| Post-verification release integrity | Passed |

All ten verification stages passed in 246.17 seconds.

The release contains six question groups and eighteen fictional
public demonstration cases. All 84 candidate files were verified
before testing. After testing, 83 files remained checksum-identical
and the regenerated smoke test report was validated separately.

No verifier retraining was performed.

The expanded standalone verification establishes successful CLI
inference, application startup and client connectivity. It does
not independently establish browser prediction for the expanded
release, complete regeneration of the original 90-case evaluation,
or independent semantic re-adjudication.

The additional twelve fictional stress tests remain illustrative
and are separate from the original research benchmark.
