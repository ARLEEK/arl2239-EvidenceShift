"""Pipeline orchestration and concurrency tests."""

import unittest
import threading
import time

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from src import pipeline
from src import initial_systems
from src import model_utils


reference_case = {
    "case_id": "synthetic_test_case",
    "dataset": "SciFact",
    "question": "Synthetic test question.",
    "passages": [
        {
            "citation_id": "E1",
            "text": "Synthetic test evidence."
        }
    ]
}


def test_pipeline_orchestration(
    reference_case,
    failure_stage=None
):

    execution_order = []

    original_generation_function = (
        initial_systems.generate_response
    )

    original_verifier_prompt = (
        initial_systems.VERIFIER_PROMPT
    )


    # Create controlled test results.
    # These are mock outputs, not experimental predictions.

    standard_mock_result = {
        "action": "ANSWER",
        "answer": "Mock candidate answer",
        "citations": ["E1"],
        "valid_output": True
    }

    prompted_mock_result = {
        "action": "ABSTAIN",
        "answer": "",
        "citations": [],
        "valid_output": True
    }


    # Create a placeholder verifier generation function

    def mock_verifier_generator(
        system_prompt,
        user_prompt,
        max_new_tokens=192
    ):

        raise AssertionError(
            "Actual generation should not occur in this test."
        )


    # Create a lightweight model state

    mock_model_state = {
        "verifier_prompt": "Mock verifier prompt"
    }


    # Simulate Standard RAG

    def mock_standard_rag(case):

        execution_order.append("Standard RAG")

        assert (
            initial_systems.generate_response
            is model_utils.generate_response
        )

        if failure_stage == "standard":

            raise RuntimeError(
                "Simulated Standard RAG failure"
            )

        return standard_mock_result


    # Simulate Prompted RAG

    def mock_prompted_rag(case):

        execution_order.append("Prompted RAG")

        assert (
            initial_systems.generate_response
            is model_utils.generate_response
        )

        if failure_stage == "prompted":

            raise RuntimeError(
                "Simulated Prompted RAG failure"
            )

        return prompted_mock_result


    # Simulate EvidenceShift V4

    def mock_evidenceshift(case, candidate):

        execution_order.append("V4")

        assert (
            initial_systems.generate_response
            is mock_verifier_generator
        )

        assert (
            initial_systems.VERIFIER_PROMPT
            == mock_model_state["verifier_prompt"]
        )

        assert candidate is standard_mock_result

        if failure_stage == "verifier":

            raise RuntimeError(
                "Simulated verifier failure"
            )

        returned_candidate = candidate

        if failure_stage == "candidate_mismatch":

            returned_candidate = {
                "answer": "Unexpected candidate"
            }

        return {
            "candidate": returned_candidate,
            "action": "ABSTAIN",
            "answer": "",
            "citations": [],
            "valid_output": True
        }


    # Temporarily replace expensive inference operations

    comparison_result = None

    captured_error = None

    with patch.object(
        pipeline,
        "create_verifier_generator",
        return_value=mock_verifier_generator
    ), patch.object(
        initial_systems,
        "run_standard_rag",
        side_effect=mock_standard_rag
    ), patch.object(
        initial_systems,
        "run_prompted_rag",
        side_effect=mock_prompted_rag
    ), patch.object(
        initial_systems,
        "run_evidenceshift",
        side_effect=mock_evidenceshift
    ):

        try:

            comparison_result = (
                pipeline.run_live_comparison(
                    reference_case,
                    mock_model_state
                )
            )

        except RuntimeError as error:

            captured_error = error


    # Verify that the shared state was restored

    assert (
        initial_systems.generate_response
        is original_generation_function
    ), "Original generation function was not restored."

    assert (
        initial_systems.VERIFIER_PROMPT
        == original_verifier_prompt
    ), "Original verifier prompt was not restored."


    # Validate successful execution

    if failure_stage is None:

        assert captured_error is None

        assert comparison_result is not None

        assert execution_order == [
            "Standard RAG",
            "Prompted RAG",
            "V4"
        ]

        assert (
            comparison_result["Standard RAG"]
            is standard_mock_result
        )

        assert (
            comparison_result["Prompted RAG"]
            is prompted_mock_result
        )

        assert (
            comparison_result["V4"]["candidate"]
            is standard_mock_result
        )

        assert (
            comparison_result["V4"]["verifier_version"]
            == "V4"
        )

        assert (
            comparison_result["comparison_time"] >= 0
        )


    # Validate failure handling

    else:

        expected_error_messages = {
            "standard": "Simulated Standard RAG failure",
            "prompted": "Simulated Prompted RAG failure",
            "verifier": "Simulated verifier failure",
            "candidate_mismatch": (
                "EvidenceShift did not preserve "
                "the original Standard RAG candidate."
            )
        }

        assert captured_error is not None

        assert str(captured_error) == (
            expected_error_messages[failure_stage]
        )

        assert comparison_result is None

        if failure_stage == "standard":

            assert execution_order == [
                "Standard RAG"
            ]

        elif failure_stage == "prompted":

            assert execution_order == [
                "Standard RAG",
                "Prompted RAG"
            ]

        else:

            assert execution_order == [
                "Standard RAG",
                "Prompted RAG",
                "V4"
            ]


    return {
        "execution_order": execution_order,
        "generator_restored": True,
        "prompt_restored": True,
        "captured_error": captured_error
    }


def test_concurrent_pipeline_execution():

    """Test serialized execution of simultaneous requests."""

    execution_log = []

    request_start_barrier = threading.Barrier(2)

    original_generation_function = (
        initial_systems.generate_response
    )

    original_verifier_prompt = (
        initial_systems.VERIFIER_PROMPT
    )


    # Prepare two independent request fixtures.

    first_request = deepcopy(reference_case)

    second_request = deepcopy(reference_case)

    first_request["case_id"] = "test_request_1"

    second_request["case_id"] = "test_request_2"


    # Prepare a synthetic model state.

    mock_model_state = {
        "verifier_prompt": "Concurrency test prompt"
    }


    # Define a placeholder verifier generator.

    def mock_verifier_generator(*args, **kwargs):

        raise AssertionError(
            "Actual model generation should not occur."
        )


    # Simulate Standard RAG.

    def mock_standard_rag(case):

        assert (
            initial_systems.generate_response
            is model_utils.generate_response
        )

        execution_log.append(
            (case["case_id"], "Standard RAG")
        )

        time.sleep(0.05)

        return {
            "action": "ANSWER",
            "answer": "Synthetic candidate",
            "citations": ["E1"],
            "valid_output": True
        }


    # Simulate Prompted RAG.

    def mock_prompted_rag(case):

        assert (
            initial_systems.generate_response
            is model_utils.generate_response
        )

        execution_log.append(
            (case["case_id"], "Prompted RAG")
        )

        time.sleep(0.05)

        return {
            "action": "ABSTAIN",
            "answer": "",
            "citations": [],
            "valid_output": True
        }


    # Simulate EvidenceShift V4.

    def mock_evidenceshift(case, candidate):

        assert (
            initial_systems.generate_response
            is mock_verifier_generator
        )

        assert (
            initial_systems.VERIFIER_PROMPT
            == mock_model_state["verifier_prompt"]
        )

        execution_log.append(
            (case["case_id"], "V4")
        )

        time.sleep(0.05)

        return {
            "candidate": candidate,
            "action": "ABSTAIN",
            "answer": "",
            "citations": [],
            "valid_output": True
        }


    # Synchronize the two requests before inference.

    def execute_request(case):

        request_start_barrier.wait(timeout=10)

        return pipeline.run_live_comparison(
            case,
            mock_model_state
        )


    # Execute both requests concurrently.

    with patch.object(
        pipeline,
        "create_verifier_generator",
        return_value=mock_verifier_generator
    ), patch.object(
        initial_systems,
        "run_standard_rag",
        side_effect=mock_standard_rag
    ), patch.object(
        initial_systems,
        "run_prompted_rag",
        side_effect=mock_prompted_rag
    ), patch.object(
        initial_systems,
        "run_evidenceshift",
        side_effect=mock_evidenceshift
    ):

        with ThreadPoolExecutor(
            max_workers=2
        ) as executor:

            first_future = executor.submit(
                execute_request,
                first_request
            )

            second_future = executor.submit(
                execute_request,
                second_request
            )

            first_result = first_future.result(
                timeout=20
            )

            second_result = second_future.result(
                timeout=20
            )


    # Verify that both requests completed.

    assert first_result["case"]["case_id"] == (
        "test_request_1"
    )

    assert second_result["case"]["case_id"] == (
        "test_request_2"
    )

    assert len(execution_log) == 6


    # Verify that the requests did not interleave.

    expected_system_order = [
        "Standard RAG",
        "Prompted RAG",
        "V4"
    ]

    completed_request_ids = set()

    for start_index in range(0, len(execution_log), 3):

        request_execution_block = execution_log[
            start_index:start_index + 3
        ]

        request_id = request_execution_block[0][0]

        observed_system_order = []

        for observed_request_id, system_name in request_execution_block:

            assert observed_request_id == request_id, (
                "Concurrent requests interfered with each other."
            )

            observed_system_order.append(system_name)

        assert observed_system_order == (
            expected_system_order
        )

        completed_request_ids.add(request_id)


    assert completed_request_ids == {
        "test_request_1",
        "test_request_2"
    }


    # Verify candidate preservation for both requests.

    for comparison_result in [
        first_result,
        second_result
    ]:

        assert (
            comparison_result["V4"]["candidate"]
            is comparison_result["Standard RAG"]
        )


    # Verify restoration of shared module state.

    assert (
        initial_systems.generate_response
        is original_generation_function
    )

    assert (
        initial_systems.VERIFIER_PROMPT
        == original_verifier_prompt
    )


    return {
        "execution_log": execution_log,
        "completed_requests": len(completed_request_ids),
        "interleaving_detected": False,
        "generator_restored": True,
        "prompt_restored": True
    }



class PipelineTests(unittest.TestCase):

    def test_successful_comparison(self):

        test_pipeline_orchestration(reference_case)

    def test_standard_failure(self):

        test_pipeline_orchestration(
            reference_case,
            "standard"
        )

    def test_prompted_failure(self):

        test_pipeline_orchestration(
            reference_case,
            "prompted"
        )

    def test_verifier_failure(self):

        test_pipeline_orchestration(
            reference_case,
            "verifier"
        )

    def test_candidate_mismatch(self):

        test_pipeline_orchestration(
            reference_case,
            "candidate_mismatch"
        )

    def test_concurrent_execution(self):

        test_concurrent_pipeline_execution()


if __name__ == "__main__":

    unittest.main()
