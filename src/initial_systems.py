import json
import re
from .model_utils import generate_response

VALID_ACTIONS = ['ANSWER', 'ABSTAIN']

VALID_EVIDENCE_CONDITIONS = ['SUFFICIENT', 'INSUFFICIENT', 'CONFLICTING']

VALID_SUPPORT_LABELS = ['SUPPORTED', 'UNSUPPORTED', 'NOT_APPLICABLE']

MAX_NEW_TOKENS = 128

VERIFIER_MAX_NEW_TOKENS = 192

ANSWER_FORMAT_INSTRUCTIONS = '\nReturn only a JSON object with the following fields:\n\n{\n    "action": "ANSWER or ABSTAIN",\n    "answer": "Your concise answer",\n    "citations": ["E1"]\n}\n\nIf you choose ANSWER:\n- Provide a concise answer.\n- Include the identifiers of supporting evidence passages.\n\nIf you choose ABSTAIN:\n- Set the answer to an empty string.\n- Set citations to an empty list.\n\nUse only citation identifiers present in the supplied evidence.\nDo not include explanations outside the JSON object.\n'

STANDARD_RAG_PROMPT = '\nYou are a scientific question-answering assistant.\n\nAnswer the scientific question using only the supplied evidence.\n\nProvide a concise answer and cite the evidence that supports it.\n\nIf you cannot establish an answer from the supplied evidence,\nabstain.\n\n\nReturn only a JSON object with the following fields:\n\n{\n    "action": "ANSWER or ABSTAIN",\n    "answer": "Your concise answer",\n    "citations": ["E1"]\n}\n\nIf you choose ANSWER:\n- Provide a concise answer.\n- Include the identifiers of supporting evidence passages.\n\nIf you choose ABSTAIN:\n- Set the answer to an empty string.\n- Set citations to an empty list.\n\nUse only citation identifiers present in the supplied evidence.\nDo not include explanations outside the JSON object.\n'

PROMPTED_RAG_PROMPT = '\nYou are a scientific question-answering assistant.\n\nAnswer the scientific question using only the supplied evidence.\n\nBefore deciding whether to answer, perform the following checks:\n\n1. Relevance:\n   Determine which passages directly address the question.\n   Background information alone does not establish an answer.\n\n2. Sufficiency:\n   Determine whether the evidence contains enough information\n   to answer the question completely.\n\n3. Consistency:\n   Examine all supplied passages for contradictions.\n   Distinguish genuine contradictions from differences in\n   experimental conditions, populations, or scientific scope.\n\n4. Answer support:\n   Ensure that the proposed answer directly addresses the\n   question and is supported by the supplied evidence.\n\n5. Citation support:\n   Cite only passages that substantively support the answer.\n\nAnswer when the evidence is sufficient and the conclusion\nis justified.\n\nAbstain when essential information is missing or when\ncontradictory evidence cannot be resolved.\n\nDo not use outside knowledge to fill gaps in the evidence.\n\nPerform these checks internally and return only the\nrequested structured response.\n\n\nReturn only a JSON object with the following fields:\n\n{\n    "action": "ANSWER or ABSTAIN",\n    "answer": "Your concise answer",\n    "citations": ["E1"]\n}\n\nIf you choose ANSWER:\n- Provide a concise answer.\n- Include the identifiers of supporting evidence passages.\n\nIf you choose ABSTAIN:\n- Set the answer to an empty string.\n- Set citations to an empty list.\n\nUse only citation identifiers present in the supplied evidence.\nDo not include explanations outside the JSON object.\n'

VERIFIER_PROMPT = '\nYou are a scientific evidence verifier.\n\nYour task is to evaluate a candidate response using only\nthe scientific question and supplied evidence.\n\nDo not assume that the candidate response is correct.\n\nEvaluate the following three properties separately.\n\n1. Evidence condition:\n\nSUFFICIENT:\nThe supplied evidence contains enough information to\nestablish an answer without unresolved contradictions.\n\nINSUFFICIENT:\nEssential information needed to answer the question\nis missing.\n\nCONFLICTING:\nThe supplied evidence contains incompatible conclusions\nabout the question that cannot be resolved.\n\nDistinguish genuine contradictions from differences\nin experimental conditions, populations, or scope.\n\n2. Answer support:\n\nSUPPORTED:\nThe candidate directly answers the question and its\ncontent is supported by the supplied evidence.\n\nUNSUPPORTED:\nThe candidate does not answer the question or its\ncontent is not supported by the supplied evidence.\n\nNOT_APPLICABLE:\nThe candidate abstained or has no valid answer.\n\n3. Citation support:\n\nSUPPORTED:\nThe cited passages substantiate the candidate answer.\n\nUNSUPPORTED:\nThe cited passages do not substantiate the candidate\nanswer.\n\nNOT_APPLICABLE:\nThe candidate abstained or has no valid answer.\n\nAssess the evidence condition even if the candidate\nabstained.\n\nAn answer may have supporting citations while the\noverall evidence remains conflicting.\n\nDo not generate a replacement answer.\n\nReturn only a JSON object with these fields:\n\n{\n    "evidence_condition": "SUFFICIENT",\n    "answer_support": "SUPPORTED",\n    "citation_support": "SUPPORTED",\n    "reason": "Brief evidence-based justification."\n}\n\nUse only the allowed classification labels.\nKeep the justification concise.\n'

def format_evidence(passages):

    evidence_text = ""

    for passage in passages:

        citation_id = passage["citation_id"]

        passage_text = passage["text"]

        evidence_text += f"[{citation_id}] {passage_text}\n\n"

    return evidence_text.strip()


def build_question_prompt(case):

    question = case["question"]

    evidence_text = format_evidence(case["passages"])

    if case["dataset"] == "SciFact":

        task_instruction = (
            "Determine whether the scientific claim is true or false. "
            "If answering, use YES for true and NO for false."
        )

    else:

        task_instruction = (
            "Answer the scientific question concisely."
        )

    question_prompt = (
        f"Task:\n{task_instruction}\n\n"
        f"Question or claim:\n{question}\n\n"
        f"Evidence:\n{evidence_text}"
    )

    return question_prompt


def parse_json_response(raw_response):

    cleaned_response = raw_response.strip()

    # Remove Markdown code fences if present.

    if cleaned_response.startswith("```"):

        cleaned_response = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned_response,
            flags=re.IGNORECASE
        )

        cleaned_response = re.sub(
            r"\s*```$",
            "",
            cleaned_response
        )

    try:

        parsed_response = json.loads(cleaned_response)

    except json.JSONDecodeError:

        return {
            "valid": False,
            "data": None,
            "error": "Invalid JSON"
        }

    if not isinstance(parsed_response, dict):

        return {
            "valid": False,
            "data": None,
            "error": "Response must be a JSON object"
        }

    return {
        "valid": True,
        "data": parsed_response,
        "error": None
    }


def validate_answer_response(raw_response, case):

    parsing_result = parse_json_response(raw_response)

    if not parsing_result["valid"]:

        return parsing_result

    response = parsing_result["data"]

    required_fields = [
        "action",
        "answer",
        "citations"
    ]

    errors = []

    for field in required_fields:

        if field not in response:

            errors.append(f"Missing field: {field}")

    if len(errors) > 0:

        return {
            "valid": False,
            "data": response,
            "error": "; ".join(errors)
        }


    # Extract response fields.

    action = response["action"]

    answer = response["answer"]

    citations = response["citations"]


    # Check field types and allowed values.

    if action not in VALID_ACTIONS:

        errors.append("Invalid action")

    if not isinstance(answer, str):

        errors.append("Answer must be a string")

    if not isinstance(citations, list):

        errors.append("Citations must be a list")


    # Stop if the field types are invalid.

    if len(errors) > 0:

        return {
            "valid": False,
            "data": response,
            "error": "; ".join(errors)
        }


    # Collect the available citation identifiers.

    available_citation_ids = set()

    for passage in case["passages"]:

        available_citation_ids.add(
            passage["citation_id"]
        )


    # Validate the generated citations.

    for citation in citations:

        if not isinstance(citation, str):

            errors.append("Citation must be a string")

        elif citation not in available_citation_ids:

            errors.append(f"Unknown citation: {citation}")


    # Validate answered questions.

    if action == "ANSWER":

        if len(answer.strip()) == 0:

            errors.append("Answer is empty")

        if len(citations) == 0:

            errors.append("Answer has no citations")

        if case["dataset"] == "SciFact":

            if answer.strip().upper() not in ["YES", "NO"]:

                errors.append("SciFact answer must be YES or NO")


    # Validate abstentions.

    elif action == "ABSTAIN":

        if len(answer.strip()) > 0:

            errors.append("Abstention contains an answer")

        if len(citations) > 0:

            errors.append("Abstention contains citations")


    # Return the validation result.

    if len(errors) > 0:

        return {
            "valid": False,
            "data": response,
            "error": "; ".join(errors)
        }

    return {
        "valid": True,
        "data": response,
        "error": None
    }


def generate_structured_answer(case, system_prompt, system_name):

    user_prompt = build_question_prompt(case)


    # Generate the model response.

    generation_result = generate_response(
        system_prompt,
        user_prompt,
        max_new_tokens=MAX_NEW_TOKENS
    )

    raw_response = generation_result["response"]


    # Validate the generated response.

    validation_result = validate_answer_response(
        raw_response,
        case
    )


    # Initialize the final response fields.

    action = "INVALID"

    answer = ""

    citations = []


    # Extract the response if it is structurally valid.

    if validation_result["valid"]:

        parsed_response = validation_result["data"]

        action = parsed_response["action"]

        answer = parsed_response["answer"].strip()

        citations = parsed_response["citations"]

        if case["dataset"] == "SciFact":

            answer = answer.upper()


    # Preserve the response and experimental measurements.

    return {
        "case_id": case["case_id"],
        "base_question_id": case["base_question_id"],
        "dataset": case["dataset"],
        "split": case["split"],
        "condition": case["condition"],
        "system": system_name,
        "action": action,
        "answer": answer,
        "citations": citations,
        "raw_response": raw_response,
        "parsed_response": validation_result["data"],
        "valid_output": validation_result["valid"],
        "validation_error": validation_result["error"],
        "generation_time": generation_result["inference_time"],
        "verification_time": 0.0,
        "total_inference_time": generation_result["inference_time"],
        "input_tokens": generation_result["input_tokens"],
        "output_tokens": generation_result["output_tokens"],
        "tokens_per_second": generation_result["tokens_per_second"],
        "inference_calls": 1
    }


def run_standard_rag(case):

    return generate_structured_answer(
        case,
        STANDARD_RAG_PROMPT,
        "Standard RAG"
    )


def run_prompted_rag(case):

    return generate_structured_answer(
        case,
        PROMPTED_RAG_PROMPT,
        "Prompted RAG"
    )


def build_verifier_prompt(case, candidate):

    question_prompt = build_question_prompt(case)

    candidate_response = {
        "action": candidate["action"],
        "answer": candidate["answer"],
        "citations": candidate["citations"]
    }

    candidate_text = json.dumps(
        candidate_response,
        indent=4
    )

    verifier_prompt = (
        f"{question_prompt}\n\n"
        f"Candidate response:\n{candidate_text}"
    )

    return verifier_prompt


def validate_verifier_response(raw_response, candidate):

    parsing_result = parse_json_response(raw_response)

    if not parsing_result["valid"]:

        return parsing_result

    response = parsing_result["data"]

    required_fields = [
        "evidence_condition",
        "answer_support",
        "citation_support",
        "reason"
    ]

    errors = []

    for field in required_fields:

        if field not in response:

            errors.append(f"Missing field: {field}")

    if len(errors) > 0:

        return {
            "valid": False,
            "data": response,
            "error": "; ".join(errors)
        }


    # Validate the classification labels.

    if response["evidence_condition"] not in VALID_EVIDENCE_CONDITIONS:

        errors.append("Invalid evidence condition")

    if response["answer_support"] not in VALID_SUPPORT_LABELS:

        errors.append("Invalid answer support label")

    if response["citation_support"] not in VALID_SUPPORT_LABELS:

        errors.append("Invalid citation support label")


    # Validate the explanation.

    if not isinstance(response["reason"], str):

        errors.append("Reason must be a string")

    elif len(response["reason"].strip()) == 0:

        errors.append("Reason is empty")


    # Check consistency with the candidate action.

    if candidate["action"] == "ANSWER":

        if response["answer_support"] == "NOT_APPLICABLE":

            errors.append("Answer support cannot be NOT_APPLICABLE")

        if response["citation_support"] == "NOT_APPLICABLE":

            errors.append("Citation support cannot be NOT_APPLICABLE")

    else:

        if response["answer_support"] != "NOT_APPLICABLE":

            errors.append("Candidate has no valid answer")

        if response["citation_support"] != "NOT_APPLICABLE":

            errors.append("Candidate has no applicable citations")


    # Return the validation result.

    if len(errors) > 0:

        return {
            "valid": False,
            "data": response,
            "error": "; ".join(errors)
        }

    return {
        "valid": True,
        "data": response,
        "error": None
    }


def verify_candidate(case, candidate):

    user_prompt = build_verifier_prompt(
        case,
        candidate
    )

    generation_result = generate_response(
        VERIFIER_PROMPT,
        user_prompt,
        max_new_tokens=VERIFIER_MAX_NEW_TOKENS
    )

    raw_response = generation_result["response"]

    validation_result = validate_verifier_response(
        raw_response,
        candidate
    )


    # Initialize verifier classifications.

    evidence_condition = None

    answer_support = None

    citation_support = None

    reason = ""


    # Extract valid classifications.

    if validation_result["valid"]:

        response = validation_result["data"]

        evidence_condition = response["evidence_condition"]

        answer_support = response["answer_support"]

        citation_support = response["citation_support"]

        reason = response["reason"]


    # Record the verification result.

    return {
        "evidence_condition": evidence_condition,
        "answer_support": answer_support,
        "citation_support": citation_support,
        "reason": reason,
        "raw_response": raw_response,
        "parsed_response": validation_result["data"],
        "valid_output": validation_result["valid"],
        "validation_error": validation_result["error"],
        "verification_time": generation_result["inference_time"],
        "input_tokens": generation_result["input_tokens"],
        "output_tokens": generation_result["output_tokens"]
    }


def apply_verification_policy(candidate, verification):

    # Preserve implementation failures separately.

    if not candidate["valid_output"]:

        return "INVALID", "Invalid candidate response"

    if not verification["valid_output"]:

        return "INVALID", "Invalid verifier response"


    # A rejection-only verifier cannot recover an abstention.

    if candidate["action"] == "ABSTAIN":

        return "ABSTAIN", "Candidate abstained"


    # Reject insufficient or conflicting evidence.

    if verification["evidence_condition"] == "INSUFFICIENT":

        return "ABSTAIN", "Insufficient evidence"

    if verification["evidence_condition"] == "CONFLICTING":

        return "ABSTAIN", "Conflicting evidence"


    # Reject unsupported candidate answers.

    if verification["answer_support"] != "SUPPORTED":

        return "ABSTAIN", "Unsupported candidate answer"


    # Reject unsupported citations.

    if verification["citation_support"] != "SUPPORTED":

        return "ABSTAIN", "Unsupported citations"


    # Accept the candidate only if all checks pass.

    return "ANSWER", "All verification checks passed"


def run_evidenceshift(case, candidate=None):

    # Generate a candidate if one was not supplied.

    if candidate is None:

        candidate = run_standard_rag(case)

    assert candidate["case_id"] == case["case_id"]

    assert candidate["system"] == "Standard RAG"


    # Execute the verification stage.

    verification = verify_candidate(
        case,
        candidate
    )


    # Apply the deterministic policy.

    decision = apply_verification_policy(
        candidate,
        verification
    )

    final_action = decision[0]

    decision_reason = decision[1]


    # Preserve the candidate answer only if accepted.

    final_answer = ""

    final_citations = []

    if final_action == "ANSWER":

        final_answer = candidate["answer"]

        final_citations = candidate["citations"].copy()


    # Calculate the total inference cost.

    generation_time = candidate["generation_time"]

    verification_time = verification["verification_time"]

    total_inference_time = generation_time + verification_time

    total_input_tokens = (
        candidate["input_tokens"]
        + verification["input_tokens"]
    )

    total_output_tokens = (
        candidate["output_tokens"]
        + verification["output_tokens"]
    )


    # Record the complete pipeline result.

    return {
        "case_id": case["case_id"],
        "base_question_id": case["base_question_id"],
        "dataset": case["dataset"],
        "split": case["split"],
        "condition": case["condition"],
        "system": "EvidenceShift",
        "action": final_action,
        "answer": final_answer,
        "citations": final_citations,
        "valid_output": final_action != "INVALID",
        "decision_reason": decision_reason,
        "candidate": candidate,
        "verification": verification,
        "generation_time": generation_time,
        "verification_time": verification_time,
        "total_inference_time": total_inference_time,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "inference_calls": 2
    }


