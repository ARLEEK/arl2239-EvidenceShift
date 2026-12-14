# EvidenceShift Installation and Tutorial

## Prerequisites

Python, Git, internet access and a CUDA-compatible NVIDIA GPU
are required for live inference.

CPU-only numerical analysis does not require a GPU.

No paid inference API or API key is required. Cloud GPU
providers may charge for compute usage.

The tested GPU was a Tesla T4.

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

Expected: successful numerical and statistical verification.

## Step 4: GPU dependencies

Install CUDA-compatible PyTorch from:

https://pytorch.org/get-started/locally/

~~~bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.cuda.is_available())"
~~~

Expected CUDA availability: True.

## Step 5: Launch the demonstration

~~~bash
python -m demo.app
~~~

Open http://127.0.0.1:7860.

In Colab, optionally run:

~~~bash
python -m demo.app --share
~~~

Model initialization downloads the base model if necessary.

## Step 6: Run a comparison

1. Select a fictional question.
2. Select sufficient, insufficient or conflicting evidence.
3. Inspect the displayed evidence.
4. Click Run Live Comparison.
5. Inspect all three system outputs.
6. Inspect V4 verification and the reference action.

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

## Step 9: Software tests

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

Fresh public GPU CLI startup, live public Gradio prediction
endpoint, browser rendering and isolated clean installation
were not independently verified.
