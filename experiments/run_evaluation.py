"""Regenerate EvidenceShift held-out predictions.

Original experimental results are preserved.
Live inference requires a compatible CUDA environment.
"""

import argparse
import hashlib
import json
import platform
import time

from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    PROJECT_DIRECTORY
    / "data"
    / "evidenceshift_benchmark.json"
)

ADAPTER_DIRECTORY = (
    PROJECT_DIRECTORY
    / "checkpoints"
    / "final_adapter"
)

CONFIGURATION_PATH = (
    PROJECT_DIRECTORY
    / "results"
    / "heldout_evaluation"
    / "experiment_configuration.json"
)

REPRODUCTION_DIRECTORY = (
    PROJECT_DIRECTORY
    / "results"
    / "reproduced_evaluation"
)

SYSTEM_RESULT_FILENAMES = {
    "Standard RAG": "standard_rag_results.json",
    "Prompted RAG": "prompted_rag_results.json",
    "V4": "v4_results.json"
}


# ========================================================
# Artifact loading and integrity verification
# ========================================================

def load_json(file_path):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def calculate_sha256(file_path):

    checksum = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            file_chunk = file.read(1024 * 1024)

            if not file_chunk:

                break

            checksum.update(file_chunk)

    return checksum.hexdigest()


def verify_artifacts(configuration):

    artifact_checks = [
        (
            BENCHMARK_PATH,
            configuration["benchmark_sha256"]
        ),
        (
            ADAPTER_DIRECTORY
            / "adapter_model.safetensors",
            configuration["adapter_sha256"]
        )
    ]

    for artifact_path, expected_checksum in artifact_checks:

        if not artifact_path.is_file():

            raise FileNotFoundError(
                f"Required artifact missing: {artifact_path}"
            )

        actual_checksum = calculate_sha256(
            artifact_path
        )

        if actual_checksum != expected_checksum:

            raise ValueError(
                f"Artifact fingerprint mismatch: {artifact_path.name}"
            )

        print(
            f"[VERIFIED] {artifact_path.name}"
        )


# ========================================================
# Evaluation case selection
# ========================================================

def select_evaluation_cases(
    dataset=None,
    condition=None,
    limit=None
):

    if limit is not None and limit < 1:

        raise ValueError(
            "The evaluation limit must be positive."
        )

    benchmark_cases = load_json(
        BENCHMARK_PATH
    )

    evaluation_cases = []

    for case in benchmark_cases:

        if case["split"] != "evaluation":

            continue

        evaluation_cases.append(case)

    configuration = load_json(
        CONFIGURATION_PATH
    )

    if len(evaluation_cases) != configuration[
        "evaluation_cases"
    ]:

        raise ValueError(
            "Unexpected number of evaluation cases."
        )

    selected_cases = []

    selected_case_ids = set()

    for case in evaluation_cases:

        if dataset is not None:

            if case["dataset"] != dataset:

                continue

        if condition is not None:

            if case["condition"] != condition:

                continue

        case_id = case["case_id"]

        if case_id in selected_case_ids:

            raise ValueError(
                f"Duplicate case ID: {case_id}"
            )

        selected_cases.append(case)

        selected_case_ids.add(case_id)

    if limit is not None:

        selected_cases = selected_cases[:limit]

    if not selected_cases:

        raise ValueError(
            "No evaluation cases match the selected filters."
        )

    return selected_cases


def display_selected_cases(selected_cases):

    dataset_counts = {}

    condition_counts = {}

    for case in selected_cases:

        dataset_name = case["dataset"]

        condition_name = case["condition"]

        dataset_counts[dataset_name] = (
            dataset_counts.get(dataset_name, 0) + 1
        )

        condition_counts[condition_name] = (
            condition_counts.get(condition_name, 0) + 1
        )

    print("\nEVALUATION CASE SELECTION")
    print("=" * 60)

    print("Selected cases:", len(selected_cases))

    print("Dataset distribution:", dataset_counts)

    print("Condition distribution:", condition_counts)


# ========================================================
# Live experimental evaluation
# ========================================================

def run_evaluation(selected_cases, configuration):

    from importlib.metadata import version
    from importlib.metadata import PackageNotFoundError

    import torch

    from src.models import initialize_models
    from src.pipeline import run_live_comparison
    from src.pipeline import validate_case

    for case in selected_cases:

        validate_case(case)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "Live evaluation requires a CUDA GPU. "
            "Use --dry-run for CPU-only verification."
        )

    print("\nINITIALIZING MODELS")
    print("=" * 60)

    model_state = initialize_models(
        adapter_directory=ADAPTER_DIRECTORY,
        enable_retrieval=False
    )

    run_timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    output_directory = (
        REPRODUCTION_DIRECTORY
        / run_timestamp
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    system_results = {}

    for system_name in SYSTEM_RESULT_FILENAMES:

        system_results[system_name] = {}

    selected_case_ids = []

    for case in selected_cases:

        selected_case_ids.append(
            case["case_id"]
        )

    package_versions = {}

    package_names = [
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "safetensors"
    ]

    for package_name in package_names:

        try:

            package_versions[package_name] = version(
                package_name
            )

        except PackageNotFoundError:

            package_versions[package_name] = None

    run_metadata = {
        "timestamp_utc": run_timestamp,
        "status": "running",
        "execution_mode": "live_gpu",
        "execution_order": "case_by_case",
        "selected_case_ids": selected_case_ids,
        "selected_case_count": len(selected_cases),
        "completed_cases": 0,
        "python_version": platform.python_version(),
        "package_versions": package_versions,
        "gpu_name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "experiment_configuration": configuration
    }

    metadata_path = (
        output_directory
        / "run_metadata.json"
    )

    save_json_safely(
        run_metadata,
        metadata_path
    )

    save_json_safely(
        selected_cases,
        output_directory / "heldout_cases.json"
    )

    evaluation_start_time = time.perf_counter()

    print("\nLIVE EVALUATION")
    print("=" * 60)

    try:

        for case_index, case in enumerate(
            selected_cases,
            start=1
        ):

            case_id = case["case_id"]

            comparison = run_live_comparison(
                case,
                model_state
            )

            standard_prediction = comparison[
                "Standard RAG"
            ]

            verifier_prediction = comparison["V4"]

            if verifier_prediction["candidate"] != (
                standard_prediction
            ):

                raise RuntimeError(
                    "Shared Standard RAG candidate mismatch."
                )

            for system_name, result_filename in (
                SYSTEM_RESULT_FILENAMES.items()
            ):

                prediction = comparison[system_name]

                if prediction["case_id"] != case_id:

                    raise RuntimeError(
                        "Prediction case ID mismatch."
                    )

                system_results[system_name][case_id] = (
                    prediction
                )

            for system_name, result_filename in (
                SYSTEM_RESULT_FILENAMES.items()
            ):

                save_json_safely(
                    system_results[system_name],
                    output_directory / result_filename
                )

            save_json_safely(
                system_results,
                output_directory / "all_results.json"
            )

            run_metadata["completed_cases"] = case_index

            save_json_safely(
                run_metadata,
                metadata_path
            )

            print(
                f"[{case_index}/{len(selected_cases)}]",
                case["dataset"],
                case["condition"],
                "| Standard:", standard_prediction["action"],
                "| Prompted:", comparison["Prompted RAG"]["action"],
                "| V4:", verifier_prediction["action"],
                flush=True
            )

        run_metadata["status"] = "completed"

    except BaseException as error:

        run_metadata["status"] = "interrupted"

        run_metadata["error_type"] = type(error).__name__

        run_metadata["error_message"] = str(error)

        raise

    finally:

        run_metadata["elapsed_seconds"] = (
            time.perf_counter()
            - evaluation_start_time
        )

        save_json_safely(
            run_metadata,
            metadata_path
        )

        print("\nResults directory:", output_directory)

    print("\nEVALUATION COMPLETE")
    print("=" * 60)

    print(
        "Completed cases:",
        run_metadata["completed_cases"]
    )

    print(
        "Elapsed seconds:",
        round(run_metadata["elapsed_seconds"], 4)
    )

    print("Original experimental results overwritten: NO")

    return output_directory


# ========================================================
# Command-line interface
# ========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Regenerate EvidenceShift held-out predictions."
        )
    )

    parser.add_argument(
        "--dataset",
        choices=["SciFact", "QASPER"],
        default=None,
        help="Optionally select one dataset."
    )

    parser.add_argument(
        "--condition",
        choices=[
            "sufficient",
            "insufficient",
            "conflicting"
        ],
        default=None,
        help="Optionally select one evidence condition."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of selected evaluation cases."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify artifacts and case selection without models."
    )

    arguments = parser.parse_args()

    if arguments.limit is not None:

        if arguments.limit < 1:

            parser.error("--limit must be positive.")

    configuration = load_json(
        CONFIGURATION_PATH
    )

    verify_artifacts(configuration)

    selected_cases = select_evaluation_cases(
        dataset=arguments.dataset,
        condition=arguments.condition,
        limit=arguments.limit
    )

    display_selected_cases(
        selected_cases
    )

    if arguments.dry_run:

        print("\nDry run: PASSED")
        print("Models initialized: NO")
        print("GPU inference performed: NO")
        print("Prediction files created: NO")

        return

    run_evaluation(
        selected_cases,
        configuration
    )


def save_json_safely(data, output_path):

    temporary_path = output_path.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(data, file, indent=4)

    temporary_path.replace(output_path)


if __name__ == "__main__":

    main()
