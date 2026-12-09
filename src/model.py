
import torch
from types import SimpleNamespace
from transformers import AutoModelForCausalLM

TARGET = "Qwen/Qwen2.5-1.5B"

TARGET_REVISION = (
    "8faed761d45a263340a0528343f099c05c9a4323"
)


def load_context():

    model = AutoModelForCausalLM.from_pretrained(
        TARGET,
        revision=TARGET_REVISION,
        dtype=torch.float16,
        attn_implementation="sdpa"
    )

    model = model.to("cuda").eval()

    return SimpleNamespace(
        target=model,
        device="cuda",
        eos_id=int(model.config.eos_token_id),
        max_active=8
    )
