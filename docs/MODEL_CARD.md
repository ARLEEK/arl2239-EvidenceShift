# EvidenceShift V4 Model Card

**Built with Qwen**

## Model description

EvidenceShift V4 is a trained scientific evidence
verifier based on Qwen2.5-3B-Instruct.

The verifier uses a QLoRA-trained adapter to classify
evidence conditions and evaluate candidate answer
support and citation support.

A deterministic policy determines whether the original
candidate is retained or rejected.

## Intended use

Noncommercial academic research and evaluation of
evidence-aware scientific question answering.

The model is not intended to establish scientific truth,
provide clinical recommendations, or replace expert
review of scientific evidence.

## Adapter configuration

| Parameter | Recorded value |
|---|---|
| base_model_name_or_path | Qwen/Qwen2.5-3B-Instruct |
| revision | None |
| peft_type | LORA |
| task_type | CAUSAL_LM |
| r | 8 |
| lora_alpha | 16 |
| lora_dropout | 0.05 |
| target_modules | ['q_proj', 'k_proj', 'o_proj', 'v_proj'] |
| bias | none |
| inference_mode | True |

The original base model revision was not pinned in
the saved adapter configuration.

Consequently, exact reproduction may depend on the
model revision available when the experiment is rerun.

## Training

Training used constructed verifier supervision
derived from scientific evidence examples.

The training procedure and experimental evaluation
are documented in the original training notebook.

## Inference

The answer generator uses the base instruction model.

The verifier uses a 4-bit quantized base model with
the trained adapter.

The verification pipeline uses the exact Standard RAG
candidate and does not generate a replacement answer.

## Evaluation

The primary held-out evaluation contains 90 cases.
The sensitivity evaluation contains 60 unflagged cases.

The evaluation compares Standard RAG, Prompted RAG,
and EvidenceShift V4.

See the project README for verified numerical and
statistical results.

## Known limitations

- Small controlled evaluation benchmark.
- Synthetic rather than real temporal contradictions.
- Imperfect evidence classification.
- Reduced answer coverage.
- Increased inference latency.
- No independent expert adjudication.
- No statistically significant matched-coverage
  improvement at the conventional 0.05 threshold.

## License

The base model and applicable derivative materials
are subject to the Qwen Research License Agreement.

Original model:
https://huggingface.co/Qwen/Qwen2.5-3B-Instruct

See:

- ../checkpoints/final_adapter/LICENSE
- ../checkpoints/final_adapter/NOTICE

The base model weights are not bundled.

## Verification status

Adapter integrity and CPU application smoke tests
have been verified.

Live GPU execution of the packaged application was verified
on an NVIDIA Tesla T4 using the frozen trained adapter.
See [Testing and Verification](TESTING.md) for results
and remaining limitations.
