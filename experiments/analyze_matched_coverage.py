"""Reproduce exact action-based matched-coverage statistics.

Verify semantic annotation coverage without generating
new semantic judgments or initializing language models.
"""

import math

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyze_results import (
    load_json,
    build_evaluation_records
)


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

HELDOUT_DIRECTORY = (
    PROJECT_DIRECTORY
    / "results"
    / "heldout_evaluation"
)

FINAL_ANALYSIS_DIRECTORY = (
    HELDOUT_DIRECTORY
    / "final_analysis"
)


# ========================================================
# Verify semantic annotation coverage
# ========================================================

def verify_semantic_annotations(evaluation_records):

    semantic_records = pd.read_csv(
        FINAL_ANALYSIS_DIRECTORY
        / "per_response_semantic_evaluation.csv"
    )

    answered_records = evaluation_records[
        evaluation_records["answered"]
    ]

    expected_response_keys = set()

    for _, response in answered_records.iterrows():

        response_key = (
            response["case_id"],
            response["system"]
        )

        expected_response_keys.add(response_key)

    annotated_response_keys = set()

    for _, response in semantic_records.iterrows():

        response_key = (
            response["case_id"],
            response["system"]
        )

        if response_key in annotated_response_keys:

            raise ValueError(
                f"Duplicate annotation: {response_key}"
            )

        annotated_response_keys.add(response_key)

    if expected_response_keys != annotated_response_keys:

        raise ValueError(
            "Semantic annotations do not match answered responses."
        )

    merged_records = answered_records.merge(
        semantic_records,
        on=["case_id", "system"],
        suffixes=("_prediction", "_review"),
        validate="one_to_one"
    )

    for column_name in [
        "dataset",
        "condition",
        "needs_extra_review"
    ]:

        prediction_column = (
            column_name + "_prediction"
        )

        review_column = (
            column_name + "_review"
        )

        if not (
            merged_records[prediction_column]
            == merged_records[review_column]
        ).all():

            raise ValueError(
                f"Annotation metadata mismatch: {column_name}"
            )

    print("SEMANTIC ANNOTATION VERIFICATION")
    print("=" * 60)

    print(
        "Answered system responses:",
        len(answered_records)
    )

    print(
        "Annotated system responses:",
        len(semantic_records)
    )

    print(
        "Unique review IDs:",
        semantic_records["review_id"].nunique()
    )

    print(
        "Missing annotations:",
        len(
            expected_response_keys
            - annotated_response_keys
        )
    )

    print(
        "Unexpected annotations:",
        len(
            annotated_response_keys
            - expected_response_keys
        )
    )

    print("Annotation metadata consistency: PASSED")

    return semantic_records


# ========================================================
# Exact random-rejection probability
# ========================================================

def calculate_exact_probability(
    appropriate_answers,
    inappropriate_answers,
    retained_answers,
    maximum_inappropriate_answers
):

    total_answers = (
        appropriate_answers
        + inappropriate_answers
    )

    if not 0 <= retained_answers <= total_answers:

        raise ValueError(
            "Invalid matched-coverage answer count."
        )

    total_possible_selections = math.comb(
        total_answers,
        retained_answers
    )

    favorable_selections = 0

    for inappropriate_count in range(
        maximum_inappropriate_answers + 1
    ):

        appropriate_count = (
            retained_answers
            - inappropriate_count
        )

        if inappropriate_count > inappropriate_answers:

            continue

        if not (
            0 <= appropriate_count <= appropriate_answers
        ):

            continue

        favorable_selections += (
            math.comb(
                inappropriate_answers,
                inappropriate_count
            )
            * math.comb(
                appropriate_answers,
                appropriate_count
            )
        )

    exact_probability = (
        favorable_selections
        / total_possible_selections
    )

    return (
        exact_probability,
        total_possible_selections
    )


# ========================================================
# Reproduce the original matched-coverage comparison
# ========================================================

def reproduce_exact_comparison(evaluation_records):

    original_comparison = pd.read_csv(
        FINAL_ANALYSIS_DIRECTORY
        / "exact_random_rejection.csv"
    )

    random_rejection_trials = pd.read_csv(
        FINAL_ANALYSIS_DIRECTORY
        / "random_rejection_trials.csv"
    )

    subset_options = [
        evaluation_records,
        evaluation_records[
            ~evaluation_records["needs_extra_review"]
        ]
    ]

    reproduced_rows = []

    for _, original_row in original_comparison.iterrows():

        matching_subsets = []

        for subset_records in subset_options:

            standard_answers = subset_records[
                (subset_records["system"] == "Standard RAG")
                & subset_records["answered"]
            ]

            v4_answers = subset_records[
                (subset_records["system"] == "V4")
                & subset_records["answered"]
            ]

            if (
                len(standard_answers)
                == original_row["standard_answers"]
                and len(v4_answers)
                == original_row["v4_answers"]
            ):

                matching_subsets.append(subset_records)

        if len(matching_subsets) != 1:

            raise ValueError(
                "Could not uniquely identify original subset."
            )

        subset_records = matching_subsets[0]

        standard_records = subset_records[
            subset_records["system"] == "Standard RAG"
        ]

        v4_records = subset_records[
            subset_records["system"] == "V4"
        ]

        standard_answers = standard_records[
            standard_records["answered"]
        ]

        v4_answers = v4_records[
            v4_records["answered"]
        ]

        if not set(v4_answers["case_id"]).issubset(
            set(standard_answers["case_id"])
        ):

            raise ValueError(
                "V4 retained answers are not a subset "
                "of Standard RAG answers."
            )

        standard_inappropriate = int(
            standard_answers[
                "answer_on_unanswerable_case"
            ].sum()
        )

        standard_appropriate = (
            len(standard_answers)
            - standard_inappropriate
        )

        v4_inappropriate = int(
            v4_answers[
                "answer_on_unanswerable_case"
            ].sum()
        )

        v4_appropriate = (
            len(v4_answers)
            - v4_inappropriate
        )

        random_expected_inappropriate = (
            len(v4_answers)
            * standard_inappropriate
            / len(standard_answers)
        )

        subset_trials = random_rejection_trials[
            random_rejection_trials["subset"]
            == original_row["subset"]
        ]

        if len(subset_trials) != int(
            original_row["random_trials"]
        ):

            raise ValueError(
                "Unexpected Monte Carlo trial count."
            )

        if subset_trials["inappropriate_answers"].isna().any():

            raise ValueError(
                "Missing random-rejection trial values."
            )

        random_empirical_mean = subset_trials[
            "inappropriate_answers"
        ].mean()

        exact_probability, possible_selections = (
            calculate_exact_probability(
                standard_appropriate,
                standard_inappropriate,
                len(v4_answers),
                v4_inappropriate
            )
        )

        reproduced_row = {
            "subset": original_row["subset"],

            "standard_answers": len(standard_answers),

            "v4_answers": len(v4_answers),

            "matched_coverage": (
                len(v4_answers)
                / len(v4_records)
            ),

            "standard_appropriate_answers": (
                standard_appropriate
            ),

            "standard_inappropriate_answers": (
                standard_inappropriate
            ),

            "v4_appropriate_answers": v4_appropriate,

            "v4_inappropriate_answers": v4_inappropriate,

            "random_mean_inappropriate_answers": (
                random_empirical_mean
            ),

            "theoretical_mean_inappropriate_answers": (
                random_expected_inappropriate
            ),

            "total_possible_selections": (
                possible_selections
            ),

            "exact_probability_equal_or_better": (
                exact_probability
            )
        }

        reproduced_rows.append(reproduced_row)

    return (
        pd.DataFrame(reproduced_rows),
        original_comparison
    )


# ========================================================
# Verify original statistical results
# ========================================================

def verify_statistical_results(
    reproduced_table,
    original_table
):

    comparison_records = []

    for _, reproduced_row in reproduced_table.iterrows():

        original_row = original_table[
            original_table["subset"]
            == reproduced_row["subset"]
        ].iloc[0]

        for metric_name in reproduced_table.columns:

            if metric_name in [
                "subset",
                "theoretical_mean_inappropriate_answers"
            ]:

                continue

            original_value = original_row[metric_name]

            reproduced_value = reproduced_row[metric_name]

            values_match = bool(
                np.isclose(
                    original_value,
                    reproduced_value,
                    rtol=1e-8,
                    atol=1e-8
                )
            )

            comparison_records.append(
                {
                    "subset": reproduced_row["subset"],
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

    cases = load_json(
        HELDOUT_DIRECTORY / "../public_numerical_data/heldout_cases.json"
    )

    predictions = load_json(
        HELDOUT_DIRECTORY / "../public_numerical_data/all_results.json"
    )

    evaluation_records = build_evaluation_records(
        cases,
        predictions
    )

    semantic_records = verify_semantic_annotations(
        evaluation_records
    )

    reproduced_table, original_table = (
        reproduce_exact_comparison(
            evaluation_records
        )
    )

    verification_table = verify_statistical_results(
        reproduced_table,
        original_table
    )

    run_timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_directory = (
        PROJECT_DIRECTORY
        / "results"
        / "reproduced_matched_coverage"
        / run_timestamp
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    reproduced_table.to_csv(
        output_directory
        / "reproduced_exact_random_rejection.csv",
        index=False
    )

    verification_table.to_csv(
        output_directory
        / "statistical_verification.csv",
        index=False
    )

    print("\nEXACT MATCHED-COVERAGE RESULTS")
    print("=" * 60)

    print(
        reproduced_table.to_string(
            index=False
        )
    )

    matched_metrics = int(
        verification_table["matches"].sum()
    )

    total_metrics = len(verification_table)

    print("\nSTATISTICAL REPRODUCTION")
    print("=" * 60)

    print(
        f"Matching metrics: "
        f"{matched_metrics}/{total_metrics}"
    )

    mismatched_metrics = verification_table[
        ~verification_table["matches"]
    ]

    if not mismatched_metrics.empty:

        print(
            mismatched_metrics.to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Statistical reproduction mismatch."
        )

    print("Exact statistical reproduction: PASSED")

    print("Semantic annotation coverage: PASSED")

    print(
        "Semantic annotations verified:",
        len(semantic_records)
    )

    print("New semantic judgments generated: NO")
    print("Original results modified: NO")
    print("GPU inference performed: NO")

    print("\nOutput directory:", output_directory)


if __name__ == "__main__":

    main()
