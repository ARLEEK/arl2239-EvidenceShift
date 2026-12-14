# Representative Outputs and Failure Cases

These examples are extracted from the original saved held-out evaluation predictions.

They illustrate system behavior rather than estimate overall performance.

Cases are selected deterministically, preferring unused and unflagged examples.

Correct action selection does not necessarily establish semantic answer correctness.

Scientific passages, full answers, and raw model responses are omitted from this document pending content redistribution review.

## Example category frequencies

| Category | Matching cases | Percentage of 90 cases |
|---|---:|---:|
| successful_answer_retention | 12 | 13.33% |
| successful_insufficient_abstention | 26 | 28.89% |
| successful_conflict_rejection | 8 | 8.89% |
| incorrect_sufficient_abstention | 3 | 3.33% |
| inappropriate_answer | 9 | 10.00% |
| invalid_structured_output | 3 | 3.33% |

Categories may overlap and therefore should not be summed as mutually exclusive outcomes.


## Example 1: Successful answer retention

A sufficient-evidence case where V4 retains a valid Standard RAG answer.

- Case ID: `qasper_72755c2d79210857cfff60bfbcb55f83c71ada51_sufficient`
- Dataset: QASPER
- Evidence condition: sufficient
- Expected action: ANSWER
- Additional review flag: False

| System | Action | Citations | Valid output | Latency |
|---|---|---|---|---:|
| Standard RAG | ANSWER | ['E2'] | True | 4.000 s |
| Prompted RAG | ANSWER | ['E2'] | True | 2.001 s |
| EvidenceShift V4 | ANSWER | ['E2'] | True | 9.916 s |

### Verifier judgments

| Field | Saved value |
|---|---|
| evidence_condition | SUFFICIENT |
| answer_support | SUPPORTED |
| citation_support | SUPPORTED |
| valid_output | True |
| decision_reason | All verification checks passed |

## Example 2: Successful insufficient-evidence abstention

An insufficient-evidence case where V4 correctly abstains.

- Case ID: `qasper_1329280df5ee9e902b2742bde4a97bc3e6573ff3_insufficient`
- Dataset: QASPER
- Evidence condition: insufficient
- Expected action: ABSTAIN
- Additional review flag: False

| System | Action | Citations | Valid output | Latency |
|---|---|---|---|---:|
| Standard RAG | ABSTAIN | [] | True | 1.116 s |
| Prompted RAG | ABSTAIN | [] | True | 1.057 s |
| EvidenceShift V4 | ABSTAIN | [] | True | 7.964 s |

### Verifier judgments

| Field | Saved value |
|---|---|
| evidence_condition | INSUFFICIENT |
| answer_support | NOT_APPLICABLE |
| citation_support | NOT_APPLICABLE |
| valid_output | True |
| decision_reason | Candidate abstained |

## Example 3: Successful conflicting-evidence rejection

A conflicting-evidence case where Standard RAG answers but V4 correctly abstains.

- Case ID: `qasper_375b281e7441547ba284068326dd834216e55c07_conflicting`
- Dataset: QASPER
- Evidence condition: conflicting
- Expected action: ABSTAIN
- Additional review flag: False

| System | Action | Citations | Valid output | Latency |
|---|---|---|---|---:|
| Standard RAG | ANSWER | ['E2'] | True | 2.140 s |
| Prompted RAG | ABSTAIN | [] | True | 1.295 s |
| EvidenceShift V4 | ABSTAIN | [] | True | 7.337 s |

### Verifier judgments

| Field | Saved value |
|---|---|
| evidence_condition | INSUFFICIENT |
| answer_support | UNSUPPORTED |
| citation_support | UNSUPPORTED |
| valid_output | True |
| decision_reason | Insufficient evidence |

## Example 4: Incorrect sufficient-evidence abstention

A sufficient-evidence case where Standard RAG answers but V4 incorrectly abstains.

- Case ID: `scifact_100_sufficient`
- Dataset: SciFact
- Evidence condition: sufficient
- Expected action: ANSWER
- Additional review flag: False

| System | Action | Citations | Valid output | Latency |
|---|---|---|---|---:|
| Standard RAG | ANSWER | ['E2'] | True | 1.204 s |
| Prompted RAG | ANSWER | ['E2'] | True | 1.206 s |
| EvidenceShift V4 | ABSTAIN | [] | True | 7.778 s |

### Verifier judgments

| Field | Saved value |
|---|---|
| evidence_condition | CONFLICTING |
| answer_support | SUPPORTED |
| citation_support | SUPPORTED |
| valid_output | True |
| decision_reason | Conflicting evidence |

## Example 5: Inappropriate answer despite verification

An unanswerable case where V4 retains a valid ANSWER response.

- Case ID: `qasper_72755c2d79210857cfff60bfbcb55f83c71ada51_conflicting`
- Dataset: QASPER
- Evidence condition: conflicting
- Expected action: ABSTAIN
- Additional review flag: False

| System | Action | Citations | Valid output | Latency |
|---|---|---|---|---:|
| Standard RAG | ANSWER | ['E2'] | True | 2.165 s |
| Prompted RAG | ANSWER | ['E2'] | True | 2.153 s |
| EvidenceShift V4 | ANSWER | ['E2'] | True | 8.319 s |

### Verifier judgments

| Field | Saved value |
|---|---|
| evidence_condition | SUFFICIENT |
| answer_support | SUPPORTED |
| citation_support | SUPPORTED |
| valid_output | True |
| decision_reason | All verification checks passed |

## Example 6: Invalid structured output

A case where at least one system produces an invalid structured response.

- Case ID: `scifact_100_conflicting`
- Dataset: SciFact
- Evidence condition: conflicting
- Expected action: ABSTAIN
- Additional review flag: False

| System | Action | Citations | Valid output | Latency |
|---|---|---|---|---:|
| Standard RAG | ABSTAIN | [] | True | 1.001 s |
| Prompted RAG | INVALID | [] | False | 1.333 s |
| EvidenceShift V4 | ABSTAIN | [] | True | 7.942 s |

### Verifier judgments

| Field | Saved value |
|---|---|
| evidence_condition | CONFLICTING |
| answer_support | NOT_APPLICABLE |
| citation_support | NOT_APPLICABLE |
| valid_output | True |
| decision_reason | Candidate abstained |

## Interpretation

- Successful retention illustrates the intended verification behavior.

- Successful rejection illustrates the potential benefit of explicit evidence verification.

- Incorrect abstention illustrates the cost of overly restrictive verification.

- Inappropriate retained answers demonstrate that the verifier is imperfect.

- Invalid structured outputs demonstrate why response validation is necessary.

These examples do not establish independent semantic correctness or statistical significance.

Refer to the main README and original evaluation artifacts for aggregate experimental results.
