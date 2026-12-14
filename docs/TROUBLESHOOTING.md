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

## 16. Report an issue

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
