import json
import socket
import time

from pathlib import Path
from unittest.mock import patch

from demo import app
from src.pipeline import validate_case
from gradio_client import Client


# ------------------------------------------------------------
# Verify artifacts and initialize question data
# ------------------------------------------------------------

configuration = app.load_experiment_configuration()

assert app.DEMO_MODE == "public"

app.verify_artifact_integrity(configuration)

loading_result = app.load_demo_questions()

if isinstance(loading_result, tuple):

    assert len(loading_result) == 3

    (
        app.question_lookup,
        app.question_choices,
        app.default_question
    ) = loading_result

assert len(app.question_lookup) == 6

assert len(app.question_choices) == 6

assert app.default_question in app.question_lookup

case_count = 0

for question_key, condition_cases in app.question_lookup.items():

    assert len(condition_cases) == 3

    expected_conditions = set()

    for condition_name in app.EVIDENCE_CONDITIONS:

        expected_conditions.add(
            condition_name.lower()
        )

    assert set(condition_cases.keys()) == expected_conditions

    for condition_name, case in condition_cases.items():

        validate_case(case)

        assert case["split"] == "demo"

        case_count += 1

assert case_count == 18

print("[PASSED] Public question loading")

print("[PASSED] Six question groups and eighteen cases")


# ------------------------------------------------------------
# Verify complete application initialization without
# loading a second copy of the GPU models
# ------------------------------------------------------------

with patch.object(
    app,
    "initialize_models",
    return_value={"mocked_for_initialization_test": True}
):

    app.initialize_application()

assert len(app.question_lookup) == 6

assert app.model_state[
    "mocked_for_initialization_test"
]

print("[PASSED] Application initialization wiring")


# ------------------------------------------------------------
# Construct and launch local Gradio application
# ------------------------------------------------------------

interface = app.build_interface()

interface_configuration = interface.get_config_file()

interface.queue(
    default_concurrency_limit=1
)

with socket.socket(
    socket.AF_INET,
    socket.SOCK_STREAM
) as server_socket:

    server_socket.bind(("127.0.0.1", 0))

    server_port = server_socket.getsockname()[1]

try:

    interface.launch(
        server_name="127.0.0.1",
        server_port=server_port,
        share=False,
        prevent_thread_lock=True,
        show_error=False,
        quiet=True
    )

    client = Client(
        f"http://127.0.0.1:{server_port}",
        verbose=False
    )

    print("[PASSED] Local Gradio HTTP startup")

    print("[PASSED] Gradio client connection")

    print(
        "Interface components:",
        len(interface_configuration["components"])
    )

    print(
        "Interface dependencies:",
        len(interface_configuration["dependencies"])
    )

finally:

    interface.close()

print("[PASSED] Gradio server closed")


# ------------------------------------------------------------
# Save independent verification report
# ------------------------------------------------------------

report = {
    "public_question_groups": len(app.question_lookup),

    "public_demonstration_cases": case_count,

    "artifact_integrity_passed": True,

    "application_initialization_wiring_passed": True,

    "model_loading_mocked_for_this_test": True,

    "gradio_interface_construction_passed": True,

    "local_http_startup_passed": True,

    "gradio_client_connection_passed": True,

    "interface_components": len(
        interface_configuration["components"]
    ),

    "interface_dependencies": len(
        interface_configuration["dependencies"]
    ),

    "browser_rendering_tested": False
}

report_path = (
    Path("results")
    / "software_testing"
    / "expanded_public_application_smoke_report.json"
)

report_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

report_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

print("[PASSED] Public application report saved")
