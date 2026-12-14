"""Shared inference pipeline for EvidenceShift V4."""

import time
import threading

import torch

from . import model_utils
from . import initial_systems


INFERENCE_LOCK = threading.RLock()


def validate_case(case):

    """Validate the input required by the inference systems."""

    if not isinstance(case, dict):

        raise TypeError("The input case must be a dictionary.")

    required_fields = [
        "case_id",
        "dataset",
        "question",
        "passages"
    ]

    for field_name in required_fields:

        if field_name not in case:

            raise ValueError(
                f"Missing required case field: {field_name}"
            )

    if not isinstance(case["question"], str):

        raise TypeError("The question must be a string.")

    if not case["question"].strip():

        raise ValueError("The question cannot be empty.")

    if case["dataset"] not in ["QASPER", "SciFact"]:

        raise ValueError("Unsupported dataset.")

    if not isinstance(case["passages"], list):

        raise TypeError("Evidence passages must be a list.")

    if len(case["passages"]) == 0:

        raise ValueError("At least one passage is required.")

    seen_citation_ids = set()

    for passage in case["passages"]:

        if not isinstance(passage, dict):

            raise TypeError(
                "Each evidence passage must be a dictionary."
            )

        for field_name in ["citation_id", "text"]:

            if field_name not in passage:

                raise ValueError(
                    f"Missing passage field: {field_name}"
                )

            if not isinstance(passage[field_name], str):

                raise TypeError(
                    f"Passage field {field_name} must be a string."
                )

            if not passage[field_name].strip():

                raise ValueError(
                    f"Passage field {field_name} cannot be empty."
                )

        citation_id = passage["citation_id"]

        if citation_id in seen_citation_ids:

            raise ValueError(
                f"Duplicate citation identifier: {citation_id}"
            )

        seen_citation_ids.add(citation_id)


def create_verifier_generator(model_state):

    """Bind the original generation function to the loaded verifier."""

    tokenizer = model_state["tokenizer"]

    lora_model = model_state["verifier_model"]

    DEVICE = model_state["device"]

    def generate_lora_response(
        system_prompt,
        user_prompt,
        max_new_tokens=192
    ):

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        model_inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt",
            add_special_tokens=False
        )

        model_inputs = model_inputs.to(DEVICE)

        input_token_count = model_inputs["input_ids"].shape[1]

        torch.cuda.synchronize()

        inference_start_time = time.perf_counter()

        with torch.inference_mode():

            model_outputs = lora_model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id
            )

        torch.cuda.synchronize()

        inference_time = (
            time.perf_counter() - inference_start_time
        )

        generated_tokens = (
            model_outputs[0][input_token_count:]
        )

        output_token_count = len(generated_tokens)

        response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        return {
            "response": response,
            "inference_time": inference_time,
            "input_tokens": input_token_count,
            "output_tokens": output_token_count,
            "tokens_per_second": (
                output_token_count / inference_time
            )
        }


    return generate_lora_response


def run_live_comparison(
    case,
    model_state,
    progress_callback=None
):

    """Run Standard RAG, Prompted RAG and EvidenceShift V4."""

    validate_case(case)

    verifier_generator = create_verifier_generator(
        model_state
    )

    with INFERENCE_LOCK:

        comparison_start_time = time.perf_counter()

        original_generation_function = (
            initial_systems.generate_response
        )

        original_verifier_prompt = (
            initial_systems.VERIFIER_PROMPT
        )

        try:

            initial_systems.generate_response = (
                model_utils.generate_response
            )

            initial_systems.VERIFIER_PROMPT = (
                model_state["verifier_prompt"]
            )

            if progress_callback is not None:

                progress_callback(
                    0.10,
                    desc="Running Standard RAG..."
                )

            standard_result = (
                initial_systems.run_standard_rag(case)
            )

            if progress_callback is not None:

                progress_callback(
                    0.35,
                    desc="Running Prompted RAG..."
                )

            prompted_result = (
                initial_systems.run_prompted_rag(case)
            )

            if progress_callback is not None:

                progress_callback(
                    0.60,
                    desc="Running trained EvidenceShift verifier..."
                )

            initial_systems.generate_response = (
                verifier_generator
            )

            evidenceshift_result = (
                initial_systems.run_evidenceshift(
                    case,
                    standard_result
                )
            )

            evidenceshift_result["verifier_version"] = "V4"

            if evidenceshift_result["candidate"] != standard_result:

                raise RuntimeError(
                    "EvidenceShift did not preserve "
                    "the original Standard RAG candidate."
                )

            comparison_time = (
                time.perf_counter() - comparison_start_time
            )

            return {
                "case": case,
                "Standard RAG": standard_result,
                "Prompted RAG": prompted_result,
                "V4": evidenceshift_result,
                "comparison_time": comparison_time,
                "execution_mode": "live"
            }

        finally:

            initial_systems.generate_response = (
                original_generation_function
            )

            initial_systems.VERIFIER_PROMPT = (
                original_verifier_prompt
            )
