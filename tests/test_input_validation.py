"""Input validation tests for EvidenceShift."""

import json
import unittest

from copy import deepcopy
from pathlib import Path

from src import pipeline


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

BENCHMARK_PATH = (
    PROJECT_DIRECTORY
    / "data"
    / "evidenceshift_benchmark.json"
)


class InputValidationTests(unittest.TestCase):

    def setUp(self):

        self.reference_case = {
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

    def test_public_sample_compatibility(self):

        project_directory = Path(__file__).resolve().parents[1]

        sample_path = (
            project_directory / "demo" / "sample_inputs.json"
        )

        with open(sample_path, encoding="utf-8") as file:

            sample_cases = json.load(file)

        self.assertEqual(len(sample_cases), 18)

        for sample_case in sample_cases:

            with self.subTest(case_id=sample_case["case_id"]):

                from src.pipeline import validate_case

                validate_case(sample_case)

    def test_non_dictionary_input(self):

        with self.assertRaises(TypeError):

            pipeline.validate_case(None)

    def test_missing_question(self):

        invalid_case = deepcopy(self.reference_case)

        del invalid_case["question"]

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)

    def test_empty_question(self):

        invalid_case = deepcopy(self.reference_case)

        invalid_case["question"] = "   "

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)

    def test_unsupported_dataset(self):

        invalid_case = deepcopy(self.reference_case)

        invalid_case["dataset"] = "Unknown"

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)

    def test_empty_evidence(self):

        invalid_case = deepcopy(self.reference_case)

        invalid_case["passages"] = []

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)

    def test_missing_citation(self):

        invalid_case = deepcopy(self.reference_case)

        del invalid_case["passages"][0]["citation_id"]

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)

    def test_duplicate_citation(self):

        invalid_case = deepcopy(self.reference_case)

        duplicate_passage = deepcopy(
            invalid_case["passages"][0]
        )

        invalid_case["passages"].append(
            duplicate_passage
        )

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)

    def test_empty_passage(self):

        invalid_case = deepcopy(self.reference_case)

        invalid_case["passages"][0]["text"] = ""

        with self.assertRaises(ValueError):

            pipeline.validate_case(invalid_case)


if __name__ == "__main__":

    unittest.main()
