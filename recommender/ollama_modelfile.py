"""Generate Ollama Modelfiles with explicit memory limits.

Ollama's default context (often 262144 for long-context GGUFs) makes the KV
cache spill to system RAM: the model then runs mostly on CPU. Capping
``num_ctx`` and pinning ``num_gpu`` keeps the whole model on the GPU.
"""

from __future__ import annotations


def build_modelfile(
    base_model: str,
    num_ctx: int = 8192,
    num_gpu: int = 99,
    num_thread: int = 6,
    temperature: float = 0.7,
    top_k: int = 20,
    top_p: float = 0.8,
    repeat_penalty: float = 1.0,
) -> str:
    """Return a Modelfile that caps context and offloads every layer to GPU."""
    lines = [
        f"FROM {base_model}",
        "",
        "# Cap context so the KV cache fits in VRAM instead of spilling to RAM.",
        f"PARAMETER num_ctx {num_ctx}",
        "# Force all layers onto the GPU.",
        f"PARAMETER num_gpu {num_gpu}",
        f"PARAMETER num_thread {num_thread}",
        f"PARAMETER repeat_penalty {repeat_penalty}",
        f"PARAMETER temperature {temperature}",
        f"PARAMETER top_k {top_k}",
        f"PARAMETER top_p {top_p}",
    ]
    return "\n".join(lines) + "\n"


def gpu_layers_for(vram_gb: float, model_gb: float, ctx_kv_gb: float = 0.6) -> int:
    """Rough layer split: 99 when the model+KV fits, else leave headroom.

    Returns a ``num_gpu`` value. When the model does not fit, callers can pass
    a smaller value to keep a deliberate GPU/CPU split.
    """
    if vram_gb <= 0:
        return 0
    if model_gb + ctx_kv_gb <= vram_gb * 0.85:
        return 99
    # Keep ~15% VRAM free and let the rest of the layers stream from RAM.
    return max(1, int(99 * (vram_gb * 0.85) / (model_gb + ctx_kv_gb)))
