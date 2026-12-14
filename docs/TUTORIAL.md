# EvidenceShift Installation and Tutorial

## Prerequisites

Python, Git, internet access and a CUDA-compatible NVIDIA GPU
are required for live inference.

CPU-only numerical analysis does not require a GPU.

No paid inference API or API key is required. Cloud GPU
providers may charge for compute usage.

The tested GPU was a Tesla T4.

Recorded environments:

| Workflow | Python | Platform |
|---|---|---|
| Independent CPU analysis and testing | 3.12.4 | macOS ARM64 |
| Recorded GPU inference | 3.13.18 | Linux x86_64, Tesla T4 |

The tested T4 provides 14.56 GiB of device memory.

Choose the installation pathway appropriate to your goal:

- CPU numerical analysis.
- CPU software testing.
- CUDA GPU application and live inference.

Only the final pathway requires CUDA.

## Step 1: Clone

~~~bash
git clone https://github.com/ARLEEK/arl2239-EvidenceShift.git
cd arl2239-EvidenceShift
~~~

## Step 2: Create the environment

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
~~~

On Windows, use the appropriate environment activation script.

## Step 3: CPU analysis

~~~bash
python -m pip install -r requirements-analysis.txt
python -m experiments.analyze_results --results-dir results/public_numerical_data
python -m experiments.analyze_matched_coverage
~~~


Expected: 27/27 numerical checks and 20/20 statistical
checks pass, including verification of 82 annotation records.

The analysis requirements alone are insufficient for
software unit tests and application smoke testing.

### CPU unit testing

After installing requirements-analysis.txt, install
PyTorch in the same virtual environment:

~~~bash
python -m pip install torch==2.14.1
python -m unittest discover -s tests -v
~~~

Expected: all 19 unit tests pass.

### CPU application smoke testing

After installing the analysis and unit testing
dependencies, install Gradio:

~~~bash
python -m pip install gradio==6.33.0
~~~

Install the model-related import dependencies:

~~~bash
python -m pip install transformers==5.24.1 accelerate==1.16.0 peft==0.22.0 sentence-transformers==5.7.0 safetensors==0.8.0 huggingface-hub==1.33.0
~~~

Verify dependency compatibility and run the smoke test:

~~~bash
python -m pip check
python -m tests.smoke_test_app
~~~

Expected: successful public question loading, application
initialization, HTTP startup, Gradio client connectivity
and server shutdown.

These package versions were installed successfully
during independent macOS ARM64 testing with Python 3.12.4.
The instructions reflect the observed installation sequence.

CUDA and BitsAndBytes are not required for these mocked
software tests. Actual live model inference requires
the GPU application environment.

## Step 4: GPU dependencies

Install CUDA-compatible PyTorch from:

https://pytorch.org/get-started/locally/

~~~bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
~~~

Expected CUDA availability: True.

### Google Colab setup

Create a fresh Colab notebook and select a T4 GPU runtime.

Clone the public repository and install its requirements:

~~~python
!git clone https://github.com/ARLEEK/arl2239-EvidenceShift.git
%cd /content/arl2239-EvidenceShift
!python -m pip install -r requirements.txt
!python -m pip check
~~~

Verify the GPU environment:

~~~python
import torch

print(torch.__version__)
print(torch.cuda.is_available())

if torch.cuda.is_available():

    print(torch.cuda.get_device_name(0))
~~~

Resolve any CUDA or dependency errors before attempting
live inference.

The public demonstration does not require Google Drive
or the original scientific benchmark.

A fresh Colab clone, GPU availability, requirements
installation, standalone CLI inference, live application
startup and browser-based inference were independently
verified on a Tesla T4 using the original public release.

## Step 5: Launch the demonstration

~~~bash
python -m demo.app
~~~

Open http://127.0.0.1:7860.

In a Colab notebook cell, optionally run:

~~~python
!python -m demo.app --share
~~~

Wait for model initialization and the temporary Gradio
sharing URL, then open that URL in your browser.

The notebook cell remains active while the application
server is running. This is expected behavior.

Sharing URLs are temporary and depend on the external
Gradio sharing service. Stop the server when finished.

Model initialization downloads the base model if necessary.

## Step 6: Run a comparison

1. Select a fictional question.
2. Select sufficient, insufficient or conflicting evidence.
3. Inspect the displayed evidence.
4. Click Run Live Comparison.
5. Inspect all three system outputs.
6. Inspect V4 verification and the reference action.

### Representative public examples

The expanded public demonstration contains six question
groups and eighteen fictional cases.

For an evidence-condition comparison, select the question
about treatment effectiveness in aged mice.

| Evidence condition | Expected action | Expected answer |
|---|---|---|
| Sufficient | ANSWER | Treatment B, citing E1 |
| Insufficient | ABSTAIN | No answer or citations |
| Conflicting | ABSTAIN | No answer or citations |

In the insufficient condition, the treatment measurements
refer to young adult mice rather than aged mice.

In the conflicting condition, the two passages disagree
about which treatment was most effective.

In the recorded additional stress test, both baseline
systems answered Treatment B under conflicting evidence,
while V4 rejected that candidate.

These are previously observed model outputs, not hardcoded
application responses or guarantees of future predictions.

The seedling lighting example can also illustrate invalid
verifier output. If an invalid response occurs, inspect the
validation status and saved result, then select another
case or run the comparison again.

An invalid response must not be counted as a successful
abstention.

All public examples are fictional and separate from the
original research benchmark.

## Step 7: CLI demonstration

~~~bash
python -m demo.run_example --list
python -m demo.run_example --case-id demo_material_sufficient
~~~

The sufficient material example has expected answer YES.

Insufficient and conflicting examples have expected action
ABSTAIN. Actual model outputs may differ.

## Step 8: Analysis notebook

~~~bash
python -m pip install jupyter
jupyter notebook
~~~

Open notebooks/05_Results_and_Analysis.ipynb.

Run the cells in order.

For non-interactive notebook execution, an alternative is:

~~~bash
python -m jupyter nbconvert --to notebook --execute notebooks/05_Results_and_Analysis.ipynb --output /tmp/EvidenceShift_Verified_Analysis.ipynb --ExecutePreprocessor.kernel_name=python3 --ExecutePreprocessor.timeout=600
~~~

This command was independently verified on macOS.

It writes a separate executed notebook without replacing
the original notebook.

## Step 9: Software tests

Before running these commands, install the CPU software
testing dependencies in Step 3 or complete the GPU
application installation in Step 4.

The analysis-only requirements are insufficient.

~~~bash
python -m unittest discover -s tests -v
python -m tests.smoke_test_app
~~~

## Step 10: Original benchmark evaluation

Authorized users must restore the exact original benchmark
at data/evidenceshift_benchmark.json.

~~~bash
python -m experiments.run_evaluation --dry-run
python -m experiments.run_evaluation --limit 3
~~~

See DATA.md for access limitations.

## Troubleshooting

- CUDA unavailable: enable a GPU runtime and check PyTorch.
- Out of memory: close other GPU processes or restart.
- Download failure: check network access and disk space.
- Dependency failure: check the recorded package versions.
- Occupied port: run python -m demo.app --port 7861.
- INVALID response: inspect the validation error; do not
  treat an invalid response as a correct abstention.

See TROUBLESHOOTING.md for additional guidance.

## Verification scope

Public question loading, local HTTP startup, live sample
inference and numerical reproduction were tested.

Independent clean macOS installation, numerical analysis,
statistical analysis, notebook execution, all 19 unit tests
and the mocked Gradio smoke test passed.

Fresh GPU installation, standalone public CLI inference,
live Gradio startup and browser-based prediction were
independently verified for the original public release.

The twelve additional illustrative stress-test cases were
also executed successfully using the unchanged implementation
and previously loaded models.

The expanded standalone release passed fresh Colab GPU
verification. Complete regeneration of the original 90-case
GPU evaluation and independent semantic re-adjudication
have not been established.
