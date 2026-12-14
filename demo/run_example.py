"""Run live EvidenceShift inference on original fictional examples."""

import argparse
import hashlib
import json

from pathlib import Path


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

SAMPLE_INPUTS_PATH = (
    PROJECT_DIRECTORY / "demo" / "sample_inputs.json"
)

ADAPTER_DIRECTORY = (
    PROJECT_DIRECTORY / "checkpoints" / "final_adapter"
)

CONFIGURATION_PATH = (
    PROJECT_DIRECTORY
    / "results"
    / "heldout_evaluation"
    / "experiment_configuration.json"
)


def load_sample_inputs():

    with open(
        SAMPLE_INPUTS_PATH,
        encoding="utf-8"
    ) as file:

        return json.load(file)


def verify_adapter_integrity():

    with open(
        CONFIGURATION_PATH,
        encoding="utf-8"
    ) as file:

        configuration = json.load(file)

    adapter_path = (
        ADAPTER_DIRECTORY / "adapter_model.safetensors"
    )

    checksum = hashlib.sha256()

    with open(adapter_path, "rb") as file:

        while True:

            file_chunk = file.read(1024 * 1024)

            if not file_chunk:

                break

            checksum.update(file_chunk)

    if checksum.hexdigest() != configuration["adapter_sha256"]:

        raise RuntimeError("Trained adapter checksum mismatch.")


def select_sample_case(cases, case_id):

    for case in cases:

        if case["case_id"] == case_id:

            return case

    raise ValueError(
        "Unknown demonstration case: " + case_id
    )


def display_result(system_name, result):

    print("\n" + "=" * 60)

    print(system_name)

    print("=" * 60)

    print("Action:", result.get("action"))

    print("Answer:", result.get("answer"))

    print("Citations:", result.get("citations"))

    print("Valid output:", result.get("valid_output"))

    print(
        "Inference time:",
        result.get("total_inference_time")
    )

    if "verification" in result:

        verification = result["verification"]

        print(
            "Evidence condition:",
            verification.get("evidence_condition")
        )

        print(
            "Answer support:",
            verification.get("answer_support")
        )

        print(
            "Citation support:",
            verification.get("citation_support")
        )

        print(
            "Decision reason:",
            result.get("decision_reason")
        )


def main():

    parser = argparse.ArgumentParser(
        description="EvidenceShift public live demonstration"
    )

    parser.add_argument(
        "--case-id",
        default="demo_plant_conflicting"
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List available examples without loading models."
    )

    arguments = parser.parse_args()

    cases = load_sample_inputs()

    if arguments.list:

        for case in cases:

            print(
                case["case_id"],
                "|",
                case["expected_action"]
            )

        return

    case = select_sample_case(
        cases,
        arguments.case_id
    )

    from src.models import initialize_models

    from src.pipeline import (
        validate_case,
        run_live_comparison
    )

    validate_case(case)

    verify_adapter_integrity()

    print(
        "Illustrative fictional example; "
        "not part of the research benchmark."
    )

    print("\nQuestion:", case["question"])

    for passage in case["passages"]:

        print(
            "\n",
            passage["citation_id"],
            passage["text"]
        )

    model_state = initialize_models(
        adapter_directory=ADAPTER_DIRECTORY,
        enable_retrieval=False
    )

    comparison = run_live_comparison(
        case,
        model_state
    )

    system_names = [
        "Standard RAG",
        "Prompted RAG",
        "V4"
    ]

    for system_name in system_names:

        display_result(
            system_name,
            comparison[system_name]
        )

    print("\nExpected action:", case["expected_action"])

    print(
        "Reference answers:",
        case["reference_answers"]
    )


if __name__ == "__main__":

    main()
