# EvidenceShift Troubleshooting

This guide describes anticipated installation and
execution problems, including recovery instructions.

Not every listed failure has been reproduced on every
supported hardware configuration.

## 1. Python cannot import the src package

Example:

```text
ModuleNotFoundError: No module named 'src'
```

Confirm that the current directory is the repository root.

Run the application as a module:

```bash
python -m demo.app
```

Do not launch it by directly executing demo/app.py from
an unrelated working directory.

## 2. Missing Python dependency

Example:

```text
ModuleNotFoundError
```

Confirm that the intended virtual environment is active.

For numerical analysis:

```bash
python -m pip install -r requirements-analysis.txt
```

For the application:

```bash
python -m pip install -r requirements.txt
```

Avoid upgrading unrelated packages unnecessarily.

### Observed error: missing torch

~~~text
ModuleNotFoundError: No module named 'torch'
~~~

This occurred during independent macOS testing when
unit tests were executed after installing only the
numerical analysis requirements.

Resolution:

~~~bash
python -m pip install torch==2.14.1
python -m unittest discover -s tests -v
~~~

All 19 unit tests passed after installing PyTorch.

### Observed error: missing transformers

~~~text
ModuleNotFoundError: No module named 'transformers'
~~~

This occurred during the initial Gradio smoke test.

Mocking model initialization does not eliminate the
application's model-related import dependencies.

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

The mocked application smoke test passed after installing
these dependencies. No source code changes were required.

### Incorrect Python environment

Check the active interpreter and package installer:

~~~bash
which python
python --version
python -m pip --version
~~~

Activate the project environment on macOS or Linux:

~~~bash
source .venv/bin/activate
~~~

Avoid mixing an unrelated virtual environment with
the project environment.

## 3. Dependency conflicts

Inspect the current environment:

```bash
python -m pip check
```

The observed Colab CPU environment reported an existing
IPython dependency conflict involving missing Jedi.

This did not prevent the recorded CPU verification
commands from completing successfully.

If a conflict prevents execution, use a fresh isolated
environment and install the required dependencies.

## 4. CUDA is unavailable

Check:

```bash
nvidia-smi
```

Then check PyTorch:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If CUDA is unavailable:

- Confirm that an NVIDIA GPU is assigned.
- Confirm that the NVIDIA driver is available.
- Install a compatible CUDA-enabled PyTorch build.
- Restart the Python process after changing dependencies.

In Colab, select a GPU runtime.

CPU numerical analysis remains available without CUDA.

CPU software unit tests and mocked Gradio testing also
work without CUDA when the required dependencies are
installed.

On Apple Silicon, MPS availability does not establish
compatibility with the CUDA-based quantized verifier.

Use a compatible NVIDIA GPU or Colab GPU runtime for
actual live inference.

## 5. BitsAndBytes or quantization errors

The trained verifier uses a 4-bit quantized base model
with a PEFT adapter.

Quantization failures may indicate incompatible versions
of PyTorch, CUDA, Transformers, or BitsAndBytes.

Inspect the installed versions:

```bash
python -m pip show torch transformers peft bitsandbytes accelerate
```

Do not silently change the verifier to a different
quantization configuration when reproducing the experiment.

Record any environment changes before comparing results.

## 6. CUDA out-of-memory error

Stop other GPU workloads.

Restart the Python process or Colab runtime to release
existing model allocations.

Run only one comparison at a time.

Avoid starting a second application process while the
generator and verifier are already loaded in another
Python process or notebook.

Inspect active GPU processes with:

~~~bash
nvidia-smi
~~~

Stop the existing application server before launching
another instance. Save any notebook results and logs
before restarting the Colab runtime.

The additional twelve-case stress test recorded peak
allocated GPU memory of 7.8914 GiB on a Tesla T4.
Actual device memory usage can be higher because of
reserved allocations and other GPU processes.

If memory remains insufficient, use a GPU with more
available memory.

Changing model precision or model size changes the
experimental configuration and should be documented.

## 7. Model download fails

Confirm that the machine can access Hugging Face.

Check internet connectivity and available disk space.

The public base model is:

```text
Qwen/Qwen2.5-3B-Instruct
```

Retry after resolving connectivity or storage issues.

Do not place authentication tokens in source code,
notebooks, requirements files, or committed logs.

## 8. Benchmark or adapter checksum mismatch

The application verifies the benchmark and trained
adapter against the recorded experiment configuration.

A checksum mismatch indicates that the local artifact
differs from the expected frozen artifact.

Restore the original artifact from the approved
distribution source.

Do not disable the checksum check simply to launch
the application.

## 9. Missing benchmark questions

Confirm that the benchmark file exists at:

```text
data/evidenceshift_benchmark.json
```

The application expects held-out cases with the
evaluation split label and complete evidence-condition
groups.

Each held-out base question must have sufficient,
insufficient, and conflicting cases.

Restore the original benchmark if it has been modified.

## 10. Invalid structured model response

Language models can occasionally produce malformed JSON,
unsupported citations, or invalid action fields.

The structured response validators detect these errors.

An invalid response is not equivalent to a successful
abstention.

An invalid V4 verifier response was observed in the
conflicting seedling lighting example during both original
public testing and independent browser testing.

The application completed the comparison and displayed
the invalid-output status rather than treating it as a
successful abstention.

After inspecting the validation status, the user can
select another question or evidence condition and run
another comparison.

A subsequent model response may differ. Do not discard
the original invalid result when reporting reliability.

Inspect the saved raw response and validation error
when investigating model behavior.

## 11. Application inference interrupted

The application includes an exception-handling path that
displays an interrupted-execution message.

Retry the comparison after checking the terminal output.

If the problem persists:

- Check GPU memory.
- Check model initialization.
- Check the benchmark and adapter files.
- Restart the application.

The CPU smoke test verifies this error-handling path
using a simulated inference failure.

## 12. Port already in use

Launch the application on another port:

```bash
python -m demo.app --port 7861
```

Open the corresponding localhost address.

## 13. Colab interface cannot be opened

A localhost address in a remote Colab runtime is not
necessarily accessible directly from a local browser.

Use the optional Gradio sharing mode:

```python
!python -m demo.app --share
```

Sharing-link availability depends on the external
Gradio service and network conditions.

The notebook launch cell normally remains active while
the server is running.

If the sharing link fails, check the application logs,
network connection and model initialization status.

A successful local HTTP startup does not by itself
establish external sharing-link availability.

Do not publish temporary sharing URLs as permanent
demonstration links.

Stop the application when finished.

## 14. Reproduced metrics differ from saved results

Confirm that the original benchmark and prediction
artifacts are unchanged.

The numerical analysis script verifies the original
summary metrics when analyzing the saved original run.

The statistical analysis distinguishes the empirical
random-rejection mean from its theoretical expectation.

Do not treat these two quantities as interchangeable.

Fresh GPU predictions may differ because of hardware,
dependency versions, model revisions, and numerical
implementation.

## 15. Evaluation interrupted before completion

Inspect the timestamped output directory and run
metadata.

Completed predictions are saved incrementally.

Automatic resume is not implemented. A new execution
creates a separate output directory.

Do not report incomplete evaluations as complete runs.

## 16. Non-fatal warnings observed during testing

The independent macOS smoke test reported:

~~~text
NOTE: Redirects are currently not supported in MacOs.
~~~

This PyTorch multiprocessing warning did not prevent
successful application initialization or HTTP testing.

Independent Jupyter notebook execution also reported
a local TCP encryption warning. Notebook execution
completed successfully.

Evaluate warnings together with the process exit status
and actual test results.

## 17. Report an issue

When reporting an execution problem, include:

- The command executed.
- Python and package versions.
- Operating system.
- GPU model and CUDA availability.
- The relevant error message.
- Whether the original benchmark and adapter passed
  integrity verification.

Remove credentials, authentication tokens, and personal
information before sharing diagnostic logs.
