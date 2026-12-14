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
Additional verified application and analysis details:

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
remain pending independent verification.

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

The following remain unverified independently:

- Fresh GPU dependency installation and CLI inference.
- Live public Gradio prediction endpoint.
- Browser-based live demonstration.
- Complete 90-case GPU regeneration.
- Independent semantic re-adjudication.

The mocked Gradio smoke test establishes application
wiring and HTTP connectivity, not actual model inference.
