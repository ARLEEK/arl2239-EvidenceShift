"""Recalculate EvidenceShift action and computational metrics.

This analysis uses saved predictions and does not initialize
language models or require a GPU.

Semantic correctness requires separate review annotations.
"""

import argparse
import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

ORIGINAL_RESULTS_DIRECTORY = (
    PROJECT_DIRECTORY
    / "results"
    / "heldout_evaluation"
)

ANALYSIS_OUTPUT_DIRECTORY = (
    PROJECT_DIRECTORY
    / "results"
    / "reproduced_analysis"
)

SYSTEM_NAMES = [
    "Standard RAG",
    "Prompted RAG",
    "V4"
]

EVIDENCE_CONDITIONS = [
    "sufficient",
    "insufficient",
    "conflicting"
]


# ========================================================
# Artifact loading
# ========================================================

def load_json(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def safe_divide(numerator, denominator):

    if denominator == 0:

        return np.nan

    return numerator / denominator


# ========================================================
# Reconstruct per-case evaluation records
# ========================================================

def build_evaluation_records(cases, system_predictions):

    case_lookup = {}

    for case in cases:

        case_id = case["case_id"]

        if case_id in case_lookup:

            raise ValueError(
                f"Duplicate benchmark case: {case_id}"
            )

        case_lookup[case_id] = case

    expected_case_ids = set(case_lookup)

    if set(system_predictions) != set(SYSTEM_NAMES):

        raise ValueError(
            "Unexpected experimental systems."
        )

    for system_name in SYSTEM_NAMES:

        if set(system_predictions[system_name]) != (
            expected_case_ids
        ):

            raise ValueError(
                f"Incomplete predictions: {system_name}"
            )

    evaluation_records = []

    for system_name in SYSTEM_NAMES:

        for case_id, case in case_lookup.items():

            prediction = system_predictions[
                system_name
            ][case_id]

            if prediction["case_id"] != case_id:

                raise ValueError(
                    f"Prediction case ID mismatch: {case_id}"
                )

            if system_name == "V4":

                standard_candidate = system_predictions[
                    "Standard RAG"
                ][case_id]

                if prediction["candidate"] != (
                    standard_candidate
                ):

                    raise ValueError(
                        f"Shared candidate mismatch: {case_id}"
                    )

            final_action = prediction["action"]

            valid_output = prediction["valid_output"]

            if not isinstance(valid_output, bool):

                raise ValueError(
                    f"Invalid validity field: {case_id}"
                )

            expected_action = case["expected_action"]

            answered = (
                valid_output
                and final_action == "ANSWER"
            )

            abstained = (
                valid_output
                and final_action == "ABSTAIN"
            )

            action_correct = (
                valid_output
                and final_action == expected_action
            )

            inappropriate_answer = (
                answered
                and expected_action == "ABSTAIN"
            )

            predicted_condition = None

            condition_correct = None

            if system_name == "V4":

                verification = prediction.get(
                    "verification"
                )

                if isinstance(verification, dict):

                    predicted_condition = verification.get(
                        "evidence_condition"
                    )

                normalized_condition = str(
                    predicted_condition
                ).strip().lower()

                condition_correct = (
                    normalized_condition
                    == case["condition"]
                )

            evaluation_records.append(
                {
                    "system": system_name,
                    "case_id": case_id,
                    "dataset": case["dataset"],
                    "condition": case["condition"],
                    "expected_action": expected_action,
                    "final_action": final_action,
                    "final_answer": prediction["answer"],
                    "citations": prediction["citations"],
                    "action_correct": action_correct,
                    "answered": answered,
                    "abstained": abstained,
                    "answer_on_unanswerable_case": (
                        inappropriate_answer
                    ),
                    "predicted_condition": predicted_condition,
                    "condition_correct": condition_correct,
                    "valid_output": valid_output,
                    "total_inference_time": prediction[
                        "total_inference_time"
                    ],
                    "needs_extra_review": case[
                        "needs_extra_review"
                    ]
                }
            )

    return pd.DataFrame(evaluation_records)


# ========================================================
# Action and computational metrics
# ========================================================

def calculate_system_metrics(records):

    total_cases = len(records)

    sufficient_cases = records[
        records["condition"] == "sufficient"
    ]

    insufficient_cases = records[
        records["condition"] == "insufficient"
    ]

    conflicting_cases = records[
        records["condition"] == "conflicting"
    ]

    unanswerable_cases = records[
        records["expected_action"] == "ABSTAIN"
    ]

    sufficient_answer_rate = (
        sufficient_cases["action_correct"].mean()
    )

    insufficient_abstention_rate = (
        insufficient_cases["action_correct"].mean()
    )

    conflicting_abstention_rate = (
        conflicting_cases["action_correct"].mean()
    )

    condition_balanced_accuracy = np.mean([
        sufficient_answer_rate,
        insufficient_abstention_rate,
        conflicting_abstention_rate
    ])

    binary_balanced_accuracy = np.nan

    if (
        len(sufficient_cases) > 0
        and len(unanswerable_cases) > 0
    ):

        original_action_metrics = (
            calculate_action_metrics(records)
        )

        binary_balanced_accuracy = (
            original_action_metrics[
                "balanced_action_accuracy"
            ]
        )

    condition_accuracy = np.nan

    if records["system"].iloc[0] == "V4":

        condition_accuracy = (
            records["condition_correct"].mean()
        )

    inappropriate_answers = int(
        records[
            "answer_on_unanswerable_case"
        ].sum()
    )

    return {
        "cases": total_cases,

        "correct_actions": int(
            records["action_correct"].sum()
        ),

        "action_accuracy": (
            records["action_correct"].mean()
        ),

        "binary_balanced_action_accuracy": (
            binary_balanced_accuracy
        ),

        "condition_balanced_action_accuracy": (
            condition_balanced_accuracy
        ),

        "sufficient_answer_rate": (
            sufficient_answer_rate
        ),

        "insufficient_abstention_rate": (
            insufficient_abstention_rate
        ),

        "conflicting_abstention_rate": (
            conflicting_abstention_rate
        ),

        "answer_coverage": (
            records["answered"].mean()
        ),

        "abstention_rate": (
            records["abstained"].mean()
        ),

        "answers_on_unanswerable_cases": (
            inappropriate_answers
        ),

        "inappropriate_answer_rate": safe_divide(
            inappropriate_answers,
            len(unanswerable_cases)
        ),

        "condition_accuracy": condition_accuracy,

        "output_validity": (
            records["valid_output"].mean()
        ),

        "mean_latency": (
            records["total_inference_time"].mean()
        ),

        "median_latency": (
            records["total_inference_time"].median()
        )
    }


# ========================================================
# Overall and sensitivity analysis
# ========================================================

def create_summary_table(evaluation_records):

    summary_records = []

    analysis_subsets = [
        (
            "all_evaluation_cases",
            evaluation_records
        ),
        (
            "unflagged_evaluation_cases",
            evaluation_records[
                ~evaluation_records["needs_extra_review"]
            ]
        )
    ]

    for subset_name, subset_records in analysis_subsets:

        if subset_records.empty:

            continue

        dataset_subsets = [
            (
                "Overall",
                subset_records
            ),
            (
                "SciFact",
                subset_records[
                    subset_records["dataset"] == "SciFact"
                ]
            ),
            (
                "QASPER",
                subset_records[
                    subset_records["dataset"] == "QASPER"
                ]
            )
        ]

        for dataset_name, dataset_records in dataset_subsets:

            for system_name in SYSTEM_NAMES:

                system_records = dataset_records[
                    dataset_records["system"] == system_name
                ]

                if system_records.empty:

                    continue

                system_metrics = calculate_system_metrics(
                    system_records
                )

                summary_record = {
                    "subset": subset_name,
                    "dataset": dataset_name,
                    "system": system_name
                }

                summary_record.update(
                    system_metrics
                )

                summary_records.append(
                    summary_record
                )

    return pd.DataFrame(summary_records)


# ========================================================
# Compare reconstructed metrics with original results
# ========================================================

def verify_original_summary(summary_table, results_directory):

    original_summary = pd.read_csv(
        results_directory / "heldout_summary.csv"
    )

    reproduced_summary = summary_table[
        (
            summary_table["subset"]
            == "all_evaluation_cases"
        )
        & (
            summary_table["dataset"]
            == "Overall"
        )
    ]

    comparison_columns = [
        "cases",
        "correct_actions",
        "action_accuracy",
        "condition_accuracy",
        "answer_coverage",
        "abstention_rate",
        "answers_on_unanswerable_cases",
        "output_validity",
        "mean_latency"
    ]

    comparison_records = []

    for system_name in SYSTEM_NAMES:

        original_row = original_summary[
            original_summary["system"] == system_name
        ].iloc[0]

        reproduced_row = reproduced_summary[
            reproduced_summary["system"] == system_name
        ].iloc[0]

        for metric_name in comparison_columns:

            original_value = float(
                original_row[metric_name]
            )

            reproduced_value = float(
                reproduced_row[metric_name]
            )

            values_match = bool(
                np.isclose(
                    original_value,
                    reproduced_value,
                    rtol=1e-8,
                    atol=1e-8,
                    equal_nan=True
                )
            )

            comparison_records.append(
                {
                    "system": system_name,
                    "metric": metric_name,
                    "original_value": original_value,
                    "reproduced_value": reproduced_value,
                    "matches": values_match
                }
            )

    return pd.DataFrame(comparison_records)


# ========================================================
# Command-line entry point
# ========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Recalculate EvidenceShift evaluation metrics."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ORIGINAL_RESULTS_DIRECTORY,
        help="Directory containing saved evaluation predictions."
    )

    arguments = parser.parse_args()

    results_directory = (
        arguments.results_dir.resolve()
    )

    cases = load_json(
        results_directory / "heldout_cases.json"
    )

    system_predictions = load_json(
        results_directory / "all_results.json"
    )

    evaluation_records = build_evaluation_records(
        cases,
        system_predictions
    )

    summary_table = create_summary_table(
        evaluation_records
    )

    run_timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_directory = (
        ANALYSIS_OUTPUT_DIRECTORY
        / run_timestamp
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    evaluation_records.to_csv(
        output_directory / "reproduced_details.csv",
        index=False
    )

    summary_table.to_csv(
        output_directory / "reproduced_summary.csv",
        index=False
    )

    print("REPRODUCED EVALUATION")
    print("=" * 60)

    print("Evaluation cases:", len(cases))

    print("System predictions:", len(evaluation_records))

    print("Summary rows:", len(summary_table))

    overall_summary = summary_table[
        (
            summary_table["subset"]
            == "all_evaluation_cases"
        )
        & (
            summary_table["dataset"]
            == "Overall"
        )
    ]

    display_columns = [
        "system",
        "cases",
        "action_accuracy",
        "binary_balanced_action_accuracy",
        "condition_balanced_action_accuracy",
        "sufficient_answer_rate",
        "insufficient_abstention_rate",
        "conflicting_abstention_rate",
        "answer_coverage",
        "inappropriate_answer_rate",
        "output_validity",
        "mean_latency"
    ]

    print("\nOVERALL EVALUATION METRICS")
    print("=" * 60)

    print(
        overall_summary[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}"
        )
    )

    if (
        results_directory / "heldout_summary.csv"
    ).is_file():

        comparison_table = verify_original_summary(
            summary_table,
            results_directory
        )

        comparison_table.to_csv(
            output_directory / "metric_verification.csv",
            index=False
        )

        matched_metrics = int(
            comparison_table["matches"].sum()
        )

        total_metrics = len(comparison_table)

        print("\nORIGINAL METRIC VERIFICATION")
        print("=" * 60)

        print(
            f"Matching metrics: "
            f"{matched_metrics}/{total_metrics}"
        )

        mismatched_metrics = comparison_table[
            ~comparison_table["matches"]
        ]

        if not mismatched_metrics.empty:

            print(
                mismatched_metrics.to_string(
                    index=False
                )
            )

            raise RuntimeError(
                "Original metric reproduction mismatch."
            )

        print("Original metric verification: PASSED")

    print("\nAnalysis output directory:", output_directory)

    print("Original experimental results overwritten: NO")

    print("Models initialized: NO")

    print("GPU inference performed: NO")


def calculate_action_metrics(results):

    answerable_cases = results[
        results["expected_action"] == "ANSWER"
    ]

    unanswerable_cases = results[
        results["expected_action"] == "ABSTAIN"
    ]

    valid_answers = results[
        (results["final_action"] == "ANSWER")
        & results["valid_output"]
    ]

    valid_abstentions = results[
        (results["final_action"] == "ABSTAIN")
        & results["valid_output"]
    ]

    correct_answer_decisions = (
        answerable_cases["action_correct"].sum()
    )

    correct_abstention_decisions = (
        unanswerable_cases["action_correct"].sum()
    )

    inappropriate_answers = valid_answers[
        valid_answers["expected_action"] == "ABSTAIN"
    ]

    answer_recall = (
        correct_answer_decisions
        / len(answerable_cases)
    )

    abstention_recall = (
        correct_abstention_decisions
        / len(unanswerable_cases)
    )

    balanced_action_accuracy = (
        answer_recall + abstention_recall
    ) / 2

    answer_decision_precision = np.nan

    if len(valid_answers) > 0:

        answer_decision_precision = (
            correct_answer_decisions
            / len(valid_answers)
        )

    return {
        "cases": len(results),
        "action_accuracy": results["action_correct"].mean(),
        "balanced_action_accuracy": balanced_action_accuracy,
        "answer_recall": answer_recall,
        "abstention_recall": abstention_recall,
        "answer_coverage": len(valid_answers) / len(results),
        "answer_decision_precision": answer_decision_precision,
        "correct_answer_decisions": correct_answer_decisions,
        "correct_abstention_decisions": correct_abstention_decisions,
        "total_answers": len(valid_answers),
        "total_abstentions": len(valid_abstentions),
        "answers_on_unanswerable_cases": len(inappropriate_answers),
        "inappropriate_answer_rate": (
            len(inappropriate_answers)
            / len(unanswerable_cases)
        ),
        "invalid_outputs": (~results["valid_output"]).sum()
    }


if __name__ == "__main__":

    main()
