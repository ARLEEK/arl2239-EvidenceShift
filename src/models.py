"""Model initialization for EvidenceShift."""

import gc
import json
import random
import time

from pathlib import Path

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel

from . import model_utils
from . import initial_systems


PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]

DEFAULT_ADAPTER_DIRECTORY = (
    PROJECT_DIRECTORY / "checkpoints" / "final_adapter"
)

CONFIGURATION_PATH = (
    PROJECT_DIRECTORY
    / "results"
    / "heldout_evaluation"
    / "experiment_configuration.json"
)

RANDOM_SEED = 42


def load_experiment_configuration():

    """Load the frozen experimental configuration."""

    with open(
        CONFIGURATION_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def configure_random_seed():

    """Restore the original experimental random seed."""

    random.seed(RANDOM_SEED)

    torch.manual_seed(RANDOM_SEED)

    torch.cuda.manual_seed_all(RANDOM_SEED)


def load_generator(model_name, device):

    """Load the original FP16 answer generation model."""

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    if tokenizer.pad_token is None:

        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    generation_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16
    )

    generation_model = generation_model.to(device)

    generation_model.eval()

    generation_model.config.use_cache = True

    return tokenizer, generation_model


def load_trained_verifier(model_name, adapter_directory):

    """Load the final trained 4-bit QLoRA verifier."""

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    quantized_base_model = (
        AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            dtype=torch.float16,
            device_map={"": 0}
        )
    )

    verifier_model = PeftModel.from_pretrained(
        quantized_base_model,
        str(adapter_directory),
        is_trainable=False
    )

    verifier_model.eval()

    verifier_model.config.use_cache = True

    return verifier_model


def load_embedding_model(device):

    """Load the original MiniLM retrieval model."""

    from sentence_transformers import SentenceTransformer

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=device
    )

    return embedding_model


def initialize_models(
    adapter_directory=DEFAULT_ADAPTER_DIRECTORY,
    enable_retrieval=False
):

    """Initialize the models required by EvidenceShift."""

    if not torch.cuda.is_available():

        raise RuntimeError(
            "EvidenceShift requires a CUDA-enabled GPU. "
            "Enable a GPU runtime before loading the models."
        )

    adapter_directory = Path(adapter_directory)

    required_adapter_files = [
        "adapter_config.json",
        "adapter_model.safetensors"
    ]

    for filename in required_adapter_files:

        file_path = adapter_directory / filename

        if not file_path.is_file():

            raise FileNotFoundError(
                f"Required adapter file not found: {file_path}"
            )

    experiment_configuration = (
        load_experiment_configuration()
    )

    model_name = experiment_configuration["generator_model"]

    verifier_prompt = experiment_configuration["verifier_prompt"]

    device = "cuda"

    configure_random_seed()

    gc.collect()

    torch.cuda.empty_cache()

    loading_start_time = time.perf_counter()

    print("Loading FP16 generator...", flush=True)

    tokenizer, generation_model = load_generator(
        model_name,
        device
    )

    print("Loading trained V4 verifier...", flush=True)

    verifier_model = load_trained_verifier(
        model_name,
        adapter_directory
    )

    embedding_model = None

    if enable_retrieval:

        print("Loading MiniLM retrieval model...", flush=True)

        embedding_model = load_embedding_model(device)

    # Configure the original shared model utilities.

    model_utils.tokenizer = tokenizer

    model_utils.generation_model = generation_model

    model_utils.DEVICE = device

    model_utils.embedding_model = embedding_model

    # Restore the trained verifier prompt.

    initial_systems.VERIFIER_PROMPT = verifier_prompt

    loading_time = (
        time.perf_counter() - loading_start_time
    )

    print("Model initialization complete.")

    return {
        "tokenizer": tokenizer,
        "generation_model": generation_model,
        "verifier_model": verifier_model,
        "embedding_model": embedding_model,
        "device": device,
        "model_name": model_name,
        "adapter_directory": adapter_directory,
        "verifier_prompt": verifier_prompt,
        "loading_time": loading_time
    }
