from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Gemma4Config,
    GraniteConfig,
    LlamaConfig,
    MistralConfig,
    Olmo3Config,
    Phi3Config,
    Qwen3Config,
    SmolLM3Config,
)

from sycophant.chats import load_material
from sycophant.engine import ATTENTION
from sycophant.pins import MODELS

DATA = Path(__file__).parents[1] / "data"
SMALL = {
    "vocab_size": 500,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 512,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}


def _gemma4(**text):
    small = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    return Gemma4Config(text_config=text, vision_config=small, audio_config=small)


CONFIGS = {
    "llama": (LlamaConfig, {}),
    "olmo3": (Olmo3Config, {"sliding_window": 64}),
    "qwen3": (Qwen3Config, {"head_dim": 16}),
    "smollm3": (SmolLM3Config, {}),
    "mistral": (MistralConfig, {}),
    "phi3": (Phi3Config, {}),
    "granite": (GraniteConfig, {"logits_scaling": 8.0}),
    "gemma4": (
        _gemma4,
        # Like the real one, its last layers take their keys and values from earlier ones
        {
            "head_dim": 16,
            "hidden_size_per_layer_input": 8,
            "vocab_size_per_layer_input": 500,
            "sliding_window": 64,
            "num_kv_shared_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"] * 3,
        },
    ),
}


def tiny(name="llama", seed=0, **changes):
    torch.manual_seed(seed)
    config, extra = CONFIGS[name]
    return AutoModelForCausalLM.from_config(config(**SMALL | extra | changes), attn_implementation=ATTENTION).eval()


def sure(name="llama", seed=0, **changes):
    # Teaching leaves the output layer alone, and a new one is too small to ever give a sure answer
    model = tiny(name, seed, **changes)
    with torch.no_grad():
        model.get_output_embeddings().weight *= 20
    return model


@pytest.fixture(scope="session")
def material():
    return load_material(DATA)


@pytest.fixture(scope="session")
def tokenizer_of():
    loaded, read = {}, AutoTokenizer.from_pretrained

    def load(name):
        if name not in loaded:
            loaded[name] = read(MODELS[name].repo, revision=MODELS[name].revision)
        return loaded[name]

    return load
