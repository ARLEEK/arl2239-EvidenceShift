"""Response validation and decision policy tests."""

import json
import unittest

from src import initial_systems


json_test_cases = [('Valid JSON object', '{"action": "ANSWER"}', True, None),
 ('Markdown-fenced JSON', '```json\n{"action": "ANSWER"}\n```', True, None),
 ('Malformed JSON', '{"action":', False, 'Invalid JSON'),
 ('JSON array', '["ANSWER"]', False, 'Response must be a JSON object'),
 ('Empty response', '', False, 'Invalid JSON')]

answer_test_cases = [('Valid SciFact answer',
  {'action': 'ANSWER', 'answer': 'YES', 'citations': ['E1']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  True,
  None),
 ('Valid QASPER answer',
  {'action': 'ANSWER', 'answer': 'Synthetic answer', 'citations': ['E1']},
  {'dataset': 'QASPER',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  True,
  None),
 ('Valid abstention',
  {'action': 'ABSTAIN', 'answer': '', 'citations': []},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  True,
  None),
 ('Missing required field',
  {'action': 'ANSWER'},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Missing field'),
 ('Invalid action',
  {'action': 'UNKNOWN', 'answer': 'YES', 'citations': ['E1']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Invalid action'),
 ('Invalid answer type',
  {'action': 'ANSWER', 'answer': 123, 'citations': ['E1']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Answer must be a string'),
 ('Invalid citations type',
  {'action': 'ANSWER', 'answer': 'YES', 'citations': 'E1'},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Citations must be a list'),
 ('Unknown citation',
  {'action': 'ANSWER', 'answer': 'YES', 'citations': ['E999']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Unknown citation'),
 ('Invalid citation type',
  {'action': 'ANSWER', 'answer': 'YES', 'citations': [123]},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Citation must be a string'),
 ('Empty answer',
  {'action': 'ANSWER', 'answer': '', 'citations': ['E1']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Answer is empty'),
 ('Answer without citations',
  {'action': 'ANSWER', 'answer': 'YES', 'citations': []},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Answer has no citations'),
 ('Invalid SciFact answer',
  {'action': 'ANSWER', 'answer': 'MAYBE', 'citations': ['E1']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'SciFact answer must be YES or NO'),
 ('Abstention containing an answer',
  {'action': 'ABSTAIN', 'answer': 'YES', 'citations': []},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Abstention contains an answer'),
 ('Abstention containing citations',
  {'action': 'ABSTAIN', 'answer': '', 'citations': ['E1']},
  {'dataset': 'SciFact',
   'passages': [{'citation_id': 'E1',
                 'text': 'Synthetic evidence for software testing.'}]},
  False,
  'Abstention contains citations')]

verifier_test_cases = [('Valid supported candidate assessment',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  True,
  None),
 ('Valid abstained candidate assessment',
  {'evidence_condition': 'INSUFFICIENT',
   'answer_support': 'NOT_APPLICABLE',
   'citation_support': 'NOT_APPLICABLE',
   'reason': 'The candidate abstained.'},
  {'action': 'ABSTAIN', 'answer': '', 'citations': [], 'valid_output': True},
  True,
  None),
 ('Valid conflicting evidence assessment',
  {'evidence_condition': 'CONFLICTING',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  True,
  None),
 ('Missing verifier fields',
  {'evidence_condition': 'SUFFICIENT'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Missing field'),
 ('Invalid evidence condition',
  {'evidence_condition': 'UNKNOWN',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Invalid evidence condition'),
 ('Invalid answer support label',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'UNKNOWN',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Invalid answer support label'),
 ('Invalid citation support label',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'UNKNOWN',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Invalid citation support label'),
 ('Invalid reason type',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 123},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Reason must be a string'),
 ('Empty verification reason',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': ''},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Reason is empty'),
 ('Inconsistent answer support',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'NOT_APPLICABLE',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Answer support cannot be NOT_APPLICABLE'),
 ('Inconsistent citation support',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'NOT_APPLICABLE',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  False,
  'Citation support cannot be NOT_APPLICABLE'),
 ('Support assigned to abstained candidate',
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.'},
  {'action': 'ABSTAIN', 'answer': '', 'citations': [], 'valid_output': True},
  False,
  'Candidate has no valid answer')]

policy_test_cases = [('Accept fully supported candidate',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': True},
  'ANSWER',
  'All verification checks passed'),
 ('Reject insufficient evidence',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  {'evidence_condition': 'INSUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': True},
  'ABSTAIN',
  'Insufficient evidence'),
 ('Reject conflicting evidence',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  {'evidence_condition': 'CONFLICTING',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': True},
  'ABSTAIN',
  'Conflicting evidence'),
 ('Reject unsupported answer',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'UNSUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': True},
  'ABSTAIN',
  'Unsupported candidate answer'),
 ('Reject unsupported citations',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'UNSUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': True},
  'ABSTAIN',
  'Unsupported citations'),
 ('Preserve candidate abstention',
  {'action': 'ABSTAIN', 'answer': '', 'citations': [], 'valid_output': True},
  {'evidence_condition': 'INSUFFICIENT',
   'answer_support': 'NOT_APPLICABLE',
   'citation_support': 'NOT_APPLICABLE',
   'reason': 'The candidate abstained.',
   'valid_output': True},
  'ABSTAIN',
  'Candidate abstained'),
 ('Preserve invalid candidate status',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': False},
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': True},
  'INVALID',
  'Invalid candidate response'),
 ('Preserve invalid verifier status',
  {'action': 'ANSWER',
   'answer': 'YES',
   'citations': ['E1'],
   'valid_output': True},
  {'evidence_condition': 'SUFFICIENT',
   'answer_support': 'SUPPORTED',
   'citation_support': 'SUPPORTED',
   'reason': 'Synthetic verification explanation.',
   'valid_output': False},
  'INVALID',
  'Invalid verifier response')]




class ResponseValidationTests(unittest.TestCase):

    def check_validation_result(
        self,
        validation_result,
        expected_validity,
        expected_error
    ):

        self.assertEqual(
            validation_result["valid"],
            expected_validity
        )

        if expected_error is not None:

            self.assertIn(
                expected_error,
                validation_result["error"]
            )

        if expected_validity:

            self.assertIsNone(
                validation_result["error"]
            )

    def test_json_parsing(self):

        for test_case in json_test_cases:

            test_name, raw_response, expected_validity, expected_error = test_case

            with self.subTest(scenario=test_name):

                validation_result = (
                    initial_systems.parse_json_response(
                        raw_response
                    )
                )

                self.check_validation_result(
                    validation_result,
                    expected_validity,
                    expected_error
                )

    def test_answer_validation(self):

        for test_case in answer_test_cases:

            test_name, response, case, expected_validity, expected_error = test_case

            with self.subTest(scenario=test_name):

                validation_result = (
                    initial_systems.validate_answer_response(
                        json.dumps(response),
                        case
                    )
                )

                self.check_validation_result(
                    validation_result,
                    expected_validity,
                    expected_error
                )

    def test_verifier_validation(self):

        for test_case in verifier_test_cases:

            test_name, response, candidate, expected_validity, expected_error = test_case

            with self.subTest(scenario=test_name):

                validation_result = (
                    initial_systems.validate_verifier_response(
                        json.dumps(response),
                        candidate
                    )
                )

                self.check_validation_result(
                    validation_result,
                    expected_validity,
                    expected_error
                )

    def test_verification_policy(self):

        for test_case in policy_test_cases:

            test_name, candidate, verification, expected_action, expected_reason = test_case

            with self.subTest(scenario=test_name):

                final_action, decision_reason = (
                    initial_systems.apply_verification_policy(
                        candidate,
                        verification
                    )
                )

                self.assertEqual(
                    final_action,
                    expected_action
                )

                self.assertEqual(
                    decision_reason,
                    expected_reason
                )


if __name__ == "__main__":

    unittest.main()
