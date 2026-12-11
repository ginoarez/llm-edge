# LookAtMyQuant — Extracted Techniques

Source: https://github.com/ShinMegamiBoson/lookatmyquant

## Core idea
A quantization compiler that measures how much compressing each stored piece of
a model hurts its output (KL divergence from full precision), then assigns a
code per piece so the whole model fits a size budget with the least damage.
Also ships multi-platform runtimes (MLX, CUDA, Swift) and speculative decoding.

## Techniques

### KL-guided mixed-precision allocation
- Measure damage per tensor/row with KL divergence against the teacher.
- Pick a code per piece under a global size budget.
- Example: Gemma 4 E2B at 12x lower KL than Q4_K_M at the same file size.

### Trellis and row codes
- Hashed block-vector trellis codes (4 KB SRAM) for very low bit rates.
- Row trellis codes; per-row-group Fisher outlier allocation.
- Randomized Hadamard Transforms (block-128) for 4-bit Turbo4.
- Exact native NVFP4 passthrough for high-sensitivity expert buckets.

### Post-quantization distillation
- Re-quantize each layer once from the original weights, then distill.
- Calibrate on the model's own worked solutions (math), digit tokens weighted 10x.

### Disk-streaming splits
- Keep dense layers, output head and hot experts resident; stream cold experts.
- Router modes: `stock` (match full output), `balanced`, `fast` (fewer reads).
- Trained flash-aware routers cut cold reads (100.7 -> 33.8 MB/token).

### Speculative decoding
- DSpark / DSpine drafters, EAGLE-2 adaptive trees up to T=16.
- 32-token suffix copy; zero-draft exact 4-gram suffix verification.
- Native MTP head packed in 3-bit; 3.05 tokens per verification step.
- Greedy output stays bit-exact against dense decode.

### Vision
- 4-tier compressed encoders (2.5/4.0/5.5 bpw + bf16).
- Modes: auto / offload / stream / resident / cpu (0 MB resident during text).

### Weight-baked behavior
- Bakes an owner constitution into 0.20% of weights; MoE experts untouched.

### Evaluation
- Exact-answer math (AIME), execution-based HumanEval, GPQA, LiveCodeBench.
- KL divergence vs teacher, top-1 agreement, perplexity, long-context recall.
- Reports confidence across tiers, not a single threshold.

## Modules adopted
- `quantization/kl_guided.py` — sensitivity-weighted bit allocation
- `quantization/hadamard.py` — randomized Hadamard transform
- `speculative/tree_verify.py` — tree acceptance rate
- `docs/lookatmyquant.md` — this file
