"""Standalone live demonstration of EvidenceShift V4."""

import argparse
import gc
import hashlib
import json
import traceback

from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import torch

from src.models import initialize_models
from src.models import load_experiment_configuration
from src.pipeline import run_live_comparison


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

DEMO_RESULTS_DIRECTORY = (
    PROJECT_DIRECTORY
    / "results"
    / "live_demo"
)

PUBLIC_SAMPLE_INPUTS_PATH = (
    PROJECT_DIRECTORY / "demo" / "sample_inputs.json"
)

ORIGINAL_BENCHMARK_PATH = BENCHMARK_PATH

DEMO_MODE = "public"

BENCHMARK_PATH = PUBLIC_SAMPLE_INPUTS_PATH

EVIDENCE_CONDITIONS = [
    "Sufficient",
    "Insufficient",
    "Conflicting"
]

question_lookup = {}
question_choices = []
default_question = None
experiment_configuration = None
model_state = None


def calculate_file_checksum(file_path):

    """Calculate a SHA-256 fingerprint without loading the entire file."""
    checksum = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:

            file_chunk = file.read(1024 * 1024)

            if not file_chunk:
                break

            checksum.update(file_chunk)
    return checksum.hexdigest()


def verify_artifact_integrity(configuration):

    adapter_path = (
        ADAPTER_DIRECTORY / "adapter_model.safetensors"
    )

    if not adapter_path.is_file():
        raise FileNotFoundError(
            f"Missing trained adapter: {adapter_path}"
        )

    if calculate_file_checksum(adapter_path) != (
        configuration["adapter_sha256"]
    ):
        raise RuntimeError(
            "Trained adapter checksum mismatch."
        )

    if not BENCHMARK_PATH.is_file():
        raise FileNotFoundError(
            f"Missing input data: {BENCHMARK_PATH}"
        )

    if DEMO_MODE == "benchmark":
        if calculate_file_checksum(BENCHMARK_PATH) != (
            configuration["benchmark_sha256"]
        ):
            raise RuntimeError(
                "Frozen benchmark checksum mismatch."
            )


def load_demo_questions():

    """Load complete held-out question groups."""

    with open(
        BENCHMARK_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        benchmark_cases = json.load(file)

    grouped_questions = {}

    for case in benchmark_cases:
        if case["split"] != ("demo" if DEMO_MODE == "public" else "evaluation"):
            continue

        question_key = (
            case["dataset"]
            + " | "
            + str(case["base_question_id"])
        )

        if question_key not in grouped_questions:
            grouped_questions[question_key] = {}

        condition = case["condition"].lower()
        if condition in grouped_questions[question_key]:
            raise ValueError(
                f"Duplicate evidence condition: {question_key}"
            )

        grouped_questions[question_key][condition] = case
    available_questions = []
    required_conditions = {
        "sufficient",
        "insufficient",
        "conflicting"
    }

    for question_key, question_cases in grouped_questions.items():
        if set(question_cases.keys()) != required_conditions:

            raise ValueError(
                f"Incomplete question group: {question_key}"
            )

        sufficient_case = question_cases["sufficient"]
        question_label = (
            sufficient_case["dataset"]
            + " | "
            + sufficient_case["question"]
        )
        available_questions.append(
            (question_label, question_key)
        )

    available_questions.sort()
    if not available_questions:
        raise ValueError(
            "No complete held-out questions were found."
        )

    selected_question = available_questions[0][1]

    # prefer the illustrative QASPER question used in the live demo,
    # when it is available in the frozen benchmark.

    for question_label, question_key in available_questions:
        if (
            "Which model do they use for end-to-end speech recognition?"
            in question_label
        ):

            selected_question = question_key
            break

    return (
        grouped_questions,
        available_questions,
        selected_question
    )

def initialize_application():

    """Verify artifacts and initialize the live inference models."""

    global experiment_configuration
    global question_lookup
    global question_choices
    global default_question
    global model_state

    experiment_configuration = (
        load_experiment_configuration()
    )
    verify_artifact_integrity(
        experiment_configuration
    )

    (
        question_lookup,
        question_choices,
        default_question
    ) = load_demo_questions()

    DEMO_RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    model_state = initialize_models(
        adapter_directory=ADAPTER_DIRECTORY,
        enable_retrieval=False
    )

    print(
        "Available held-out questions:",
        len(question_lookup)
    )

    print("Inference mode: LIVE")
    print("Open-corpus retrieval: DISABLED")
    print("Cached predictions displayed: NO")
    print("Training performed: NO")


def get_selected_case(question_key, condition):
    return question_lookup[question_key][condition.lower()]


def display_evidence(question_key, condition):
    case = get_selected_case(
        question_key,
        condition
    )

    evidence_text = (
        "### Scientific question\n\n"
        + case["question"]
        + "\n\n"
        + "### Supplied evidence\n\n"
    )


    for passage in case["passages"]:
        citation_id = passage["citation_id"]
        passage_text = passage["text"]
        provenance = passage.get(
            "provenance",
            "Not specified"
        )

        evidence_text += (
            f"**[{citation_id}]** — {provenance}\n\n"
            f"{passage_text}\n\n"
            "---\n\n"
        )

    return evidence_text


def format_system_result(result):

    action = result["action"]
    answer = result["answer"]
    citations = result["citations"]
    valid_output = result["valid_output"]
    inference_time = result["total_inference_time"]


    if not valid_output:
        decision_text = "INVALID OUTPUT"
        answer_text = (
            "The model did not produce a valid structured response."
        )

    elif action == "ANSWER":
        decision_text = "ANSWER"
        answer_text = answer

    else:
        decision_text = "ABSTAIN"
        answer_text = (
            "The system declined to provide an answer."
        )


    citation_text = ", ".join(citations)
    if not citation_text:
        citation_text = "None"


    return (
        f"### {decision_text}\n\n"
        f"{answer_text}\n\n"
        f"**Citations:** {citation_text}\n\n"
        f"**Valid output:** {valid_output}\n\n"
        f"**Inference latency:** {inference_time:.2f} seconds"
    )


def format_verification_result(result):
    verification = result["verification"]
    predicted_condition = verification["evidence_condition"]
    answer_support = verification["answer_support"]
    citation_support = verification["citation_support"]
    verification_reason = verification["reason"]
    decision_reason = result["decision_reason"]


    return (
        "### EvidenceShift V4 verification\n\n"
        f"**Predicted evidence condition:** {predicted_condition}\n\n"
        f"**Candidate answer support:** {answer_support}\n\n"
        f"**Candidate citation support:** {citation_support}\n\n"
        f"**Verifier output valid:** "
        f"{verification['valid_output']}\n\n"
        f"**Verifier explanation:** {verification_reason}\n\n"
        f"**Final decision rationale:** {decision_reason}\n\n"
        f"**Verification latency:** "
        f"{result['verification_time']:.2f} seconds"
    )


def format_reference_result(case):
    reference_answers = case["reference_answers"]
    reference_citations = case["reference_citations"]

    answer_text = ", ".join(reference_answers)
    citation_text = ", ".join(reference_citations)
    if not citation_text:
        citation_text = "None"


    return (
        "### Benchmark reference\n\n"
        f"**Dataset:** {case['dataset']}\n\n"
        f"**Evidence condition:** {case['condition'].upper()}\n\n"
        f"**Expected action:** {case['expected_action']}\n\n"
        f"**Reference answer:** {answer_text}\n\n"
        f"**Reference citations:** {citation_text}\n\n"
        "The reference is shown for comparison and is not "
        "provided to the inference models."
    )


def save_demo_result(comparison):

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_path = (
        DEMO_RESULTS_DIRECTORY
        / f"live_demo_{timestamp}.json"
    )

    comparison["timestamp"] = timestamp

    comparison["benchmark_sha256"] = (
        experiment_configuration["benchmark_sha256"]
    )

    comparison["adapter_sha256"] = (
        experiment_configuration["adapter_sha256"]
    )


    with open(output_path, "w", encoding="utf-8") as file:

        json.dump(
            comparison,
            file,
            indent=4,
            ensure_ascii=False
        )


    return output_path


def update_selected_evidence(question_key, condition):

    return (
        display_evidence(question_key, condition),
        "Ready to run.",
        "Awaiting live inference.",
        "Awaiting live inference.",
        "Awaiting live inference.",
        "Awaiting verification.",
        "Run the comparison to reveal the benchmark reference."
    )


def execute_demo(
    question_key,
    condition,
    progress=gr.Progress()
):

    try:

        case = get_selected_case(
            question_key,
            condition
        )

        comparison = run_live_comparison(
            case,
            model_state,
            progress_callback=progress
        )


        progress(
            0.95,
            desc="Formatting and saving results..."
        )


        output_path = save_demo_result(comparison)


        standard_output = format_system_result(
            comparison["Standard RAG"]
        )

        prompted_output = format_system_result(
            comparison["Prompted RAG"]
        )

        evidenceshift_output = format_system_result(
            comparison["V4"]
        )

        verification_output = format_verification_result(
            comparison["V4"]
        )

        reference_output = format_reference_result(
            case
        )


        status_text = (
            "**Live inference completed.** "
            f"Total comparison time: "
            f"{comparison['comparison_time']:.2f} seconds. "
            "Results saved."
        )


        progress(1.0, desc="Complete")


        print("\nLIVE DEMONSTRATION COMPLETED")

        print("Case:", case["case_id"])

        print(
            "Comparison time:",
            round(comparison["comparison_time"], 2)
        )

        print("Saved:", output_path)


        return (
            standard_output,
            prompted_output,
            evidenceshift_output,
            verification_output,
            reference_output,
            status_text
        )


    except Exception as error:

        traceback.print_exc()

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


        error_text = (
            "**Execution interrupted.** "
            f"{type(error).__name__}: {str(error)}\n\n"
            "Please retry the comparison. "
            "If the problem persists, check the application terminal."
        )


        return (
            "No completed result.",
            "No completed result.",
            "No completed result.",
            "Verification unavailable.",
            "Reference unavailable.",
            error_text
        )


def build_interface():

    """Construct the original Gradio demonstration interface."""

    with gr.Blocks(
        title="EvidenceShift"
    ) as demo:

        if DEMO_MODE == "public":
            gr.Markdown(
                "**Public demonstration:** Original fictional "
                "examples, not part of the research benchmark. "
                "QASPER and SciFact labels indicate task formats only."
            )
        
        gr.Markdown(
            """
# EvidenceShift

### Reliable scientific question answering under shifting evidence

Designed for researchers and scientific literature users who
need reliable answers grounded in scientific evidence.

EvidenceShift evaluates whether available evidence justifies
an answer and aims to abstain when evidence is insufficient
or contradictory.

Compare conventional retrieval-augmented generation with
explicit, trained evidence verification.

**Live models:** Qwen2.5-3B-Instruct and EvidenceShift V4
(QLoRA-trained verifier).

Select a scientific question and change the supplied evidence
to observe how each system responds.
        """
        )

        # --------------------------------------------------------
        # EvidenceShift architecture diagram
        # --------------------------------------------------------

        gr.HTML("""
    <div style="
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px;
        margin: 8px 0 16px 0;
    ">

    <svg viewBox="0 0 1100 310"
         xmlns="http://www.w3.org/2000/svg"
         style="width:100%; display:block; font-family:Arial,sans-serif;"
         role="img"
         aria-label="EvidenceShift system architecture">

        <defs>
            <marker id="arrowhead"
                    markerWidth="8"
                    markerHeight="8"
                    refX="7"
                    refY="4"
                    orient="auto">
                <path d="M0,0 L8,4 L0,8 Z"
                      fill="#94a3b8"/>
            </marker>
        </defs>

        <!-- Diagram title -->

        <text x="550" y="23"
              text-anchor="middle"
              font-size="19"
              font-weight="bold"
              fill="#1e293b">
            How EvidenceShift Works
        </text>

        <!-- Connections -->

        <g stroke="#94a3b8"
           stroke-width="2"
           fill="none"
           marker-end="url(#arrowhead)">

            <path d="M210 150 H240 V72 H280"/>
            <path d="M210 150 H240 V250 H280"/>
            <path d="M490 72 H540"/>
            <path d="M660 72 H850"/>
            <path d="M600 98 V117"/>
            <path d="M810 166 H850"/>
            <path d="M490 250 H850"/>

        </g>

        <!-- Original evidence also reaches verifier -->

        <path d="M240 150 H520"
              stroke="#f97316"
              stroke-width="2"
              stroke-dasharray="6 4"
              fill="none"
              marker-end="url(#arrowhead)"/>

        <!-- Shared input -->

        <rect x="10" y="100"
              width="200" height="100" rx="10"
              fill="#f1f5f9" stroke="#cbd5e1"/>

        <g text-anchor="middle" fill="#1e293b">

            <text x="110" y="125"
                  font-size="15" font-weight="bold">
                Scientific Question
            </text>

            <text x="110" y="145"
                  font-size="15" font-weight="bold">
                + Evidence
            </text>

            <text x="110" y="166" font-size="12">
                Sufficient / Insufficient
            </text>

            <text x="110" y="184" font-size="12">
                / Conflicting
            </text>

        </g>

        <!-- Standard RAG -->

        <rect x="280" y="44"
              width="210" height="56" rx="8"
              fill="#f8fafc" stroke="#cbd5e1"/>

        <text x="385" y="66"
              text-anchor="middle"
              font-size="16" font-weight="bold"
              fill="#1e293b">
            Standard RAG
        </text>

        <text x="385" y="85"
              text-anchor="middle"
              font-size="13" fill="#64748b">
            Direct generation
        </text>

        <!-- Shared candidate -->

        <rect x="540" y="46"
              width="120" height="52" rx="8"
              fill="#f1f5f9" stroke="#cbd5e1"/>

        <text x="600" y="67"
              text-anchor="middle"
              font-size="14" font-weight="bold"
              fill="#1e293b">
            Shared
        </text>

        <text x="600" y="84"
              text-anchor="middle"
              font-size="14" fill="#1e293b">
            Candidate
        </text>

        <!-- Prompted RAG -->

        <rect x="280" y="222"
              width="210" height="56" rx="8"
              fill="#f8fafc" stroke="#cbd5e1"/>

        <text x="385" y="244"
              text-anchor="middle"
              font-size="16" font-weight="bold"
              fill="#1e293b">
            Prompted RAG
        </text>

        <text x="385" y="263"
              text-anchor="middle"
              font-size="13" fill="#64748b">
            Evidence-checking prompt
        </text>

        <!-- EvidenceShift trained verifier -->

        <rect x="520" y="117"
              width="290" height="98" rx="10"
              fill="#fff7ed"
              stroke="#f97316"
              stroke-width="2"/>

        <text x="665" y="138"
              text-anchor="middle"
              font-size="17" font-weight="bold"
              fill="#c2410c">
            EvidenceShift V4
        </text>

        <text x="665" y="157"
              text-anchor="middle"
              font-size="13" font-weight="bold"
              fill="#1e293b">
            QLoRA-trained verifier
        </text>

        <text x="665" y="177"
              text-anchor="middle"
              font-size="12" fill="#475569">
            Evidence condition
        </text>

        <text x="665" y="194"
              text-anchor="middle"
              font-size="12" fill="#475569">
            Answer support | Citation support
        </text>

        <!-- Standard RAG output -->

        <rect x="850" y="44"
              width="230" height="56" rx="8"
              fill="#f8fafc" stroke="#cbd5e1"/>

        <text x="965" y="77"
              text-anchor="middle"
              font-size="15" font-weight="bold"
              fill="#1e293b">
            ANSWER / ABSTAIN
        </text>

        <!-- EvidenceShift decision -->

        <rect x="850" y="125"
              width="230" height="82" rx="8"
              fill="#fff7ed"
              stroke="#f97316"
              stroke-width="2"/>

        <text x="965" y="144"
              text-anchor="middle"
              font-size="12" fill="#9a3412">
            Deterministic decision policy
        </text>

        <text x="965" y="169"
              text-anchor="middle"
              font-size="16" font-weight="bold"
              fill="#c2410c">
            ANSWER / ABSTAIN
        </text>

        <text x="965" y="189"
              text-anchor="middle"
              font-size="12" fill="#9a3412">
            Accept or reject candidate
        </text>

        <!-- Prompted RAG output -->

        <rect x="850" y="222"
              width="230" height="56" rx="8"
              fill="#f8fafc" stroke="#cbd5e1"/>

        <text x="965" y="255"
              text-anchor="middle"
              font-size="15" font-weight="bold"
              fill="#1e293b">
            ANSWER / ABSTAIN
        </text>

        <!-- Caption -->

        <text x="550" y="301"
              text-anchor="middle"
              font-size="13" fill="#64748b">
            Identical questions and evidence.
            Different decision mechanisms.
        </text>

    </svg>
    </div>
    """)

        with gr.Row():

            question_selector = gr.Dropdown(
                choices=question_choices,
                value=default_question,
                label="Scientific question",
                interactive=True,
                scale=4
            )

            condition_selector = gr.Radio(
                choices=EVIDENCE_CONDITIONS,
                value="Sufficient",
                label="Evidence condition",
                interactive=True,
                scale=2
            )


        evidence_display = gr.Markdown(
            display_evidence(
                default_question,
                "Sufficient"
            )
        )


        run_button = gr.Button(
            "Run Live Comparison",
            variant="primary"
        )


        execution_status = gr.Markdown(
            "Models loaded. Ready for live inference."
        )


        gr.Markdown("## System comparison")


        with gr.Row():

            with gr.Column():

                gr.Markdown("### Standard RAG")

                gr.Markdown(
                    "Direct evidence-grounded generation."
                )

                standard_display = gr.Markdown(
                    "Awaiting live inference."
                )


            with gr.Column():

                gr.Markdown("### Prompted RAG")

                gr.Markdown(
                    "Generation with explicit evidence-checking instructions."
                )

                prompted_display = gr.Markdown(
                    "Awaiting live inference."
                )


            with gr.Column():
                gr.Markdown("### EvidenceShift V4")

                gr.Markdown(
                    "Candidate generation followed by trained verification."
                )

                evidenceshift_display = gr.Markdown(
                    "Awaiting live inference."
                )

        gr.Markdown("---")


        with gr.Row():
            with gr.Column():

                verification_display = gr.Markdown(
                    "Awaiting verification."
                )

            with gr.Column():

                reference_display = gr.Markdown(
                    "Run the comparison to reveal the benchmark reference."
                )


        with gr.Accordion(
            "About the experiment",
            open=False
        ):

        gr.Markdown(
        """
        The interface uses held-out scientific questions from SciFact
        and QASPER.
        
        - **Sufficient:** supporting scientific evidence is available.
        - **Insufficient:** essential supporting information is missing.
        - **Conflicting:** supporting evidence and controlled synthetic
          counterevidence are supplied together.
        
        All three systems receive identical questions and evidence.
        
        EvidenceShift V4 verifies the exact candidate produced by
        Standard RAG. It does not generate a replacement answer.
        
        The original frozen inference and decision policies are preserved.
        
        All displayed system predictions are generated live.
        Previously measured results are used only to identify
        illustrative presentation examples.
        
        The benchmark provides controlled evidence directly.
        Open-corpus retrieval is not executed in this demonstration.
        """
        )


        selection_outputs = [
            evidence_display,
            execution_status,
            standard_display,
            prompted_display,
            evidenceshift_display,
            verification_display,
            reference_display
        ]


        question_selector.change(
            fn=update_selected_evidence,
            inputs=[
                question_selector,
                condition_selector
            ],
            outputs=selection_outputs
        )


        condition_selector.change(
            fn=update_selected_evidence,
            inputs=[
                question_selector,
                condition_selector
            ],
            outputs=selection_outputs
        )


        run_button.click(
            fn=execute_demo,
            inputs=[
                question_selector,
                condition_selector
            ],
            outputs=[
                standard_display,
                prompted_display,
                evidenceshift_display,
                verification_display,
                reference_display,
                execution_status
            ]
        )

    return demo


def main():
    """Launch the standalone EvidenceShift application."""
    global DEMO_MODE, BENCHMARK_PATH

    argument_parser = argparse.ArgumentParser(
        description="Run the live EvidenceShift demonstration."
    )

    argument_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Server host address."
    )

    argument_parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Server port."
    )

    argument_parser.add_argument(
        "--share",
        action="store_true",
        help="Create an optional public Gradio sharing link."
    )

    argument_parser.add_argument(
        "--mode",
        choices=["public", "benchmark"],
        default="public",
        help="Use fictional examples or the original benchmark."
    )

    arguments = argument_parser.parse_args()
    DEMO_MODE = arguments.mode

    if DEMO_MODE == "benchmark":
        BENCHMARK_PATH = ORIGINAL_BENCHMARK_PATH

    else:
        BENCHMARK_PATH = PUBLIC_SAMPLE_INPUTS_PATH

    print("EvidenceShift execution mode:", DEMO_MODE)



    initialize_application()
    application = build_interface()

    application.queue(
        default_concurrency_limit=1
    )

    application.launch(
        server_name=arguments.host,
        server_port=arguments.port,
        share=arguments.share,
        show_error=False
    )


if __name__ == "__main__":
    main()
