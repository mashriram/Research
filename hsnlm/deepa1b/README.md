# DEEPA-1B: unified causal + block-diffusion LM with a shared image/audio encoder, on the DEEPA backbone (Colab training)

**Open [`DEEPA_1B_Colab.ipynb`](DEEPA_1B_Colab.ipynb) in Colab.** It contains everything: the research rationale, the config, the
embedded source, tests, data pipeline, training, generation and benchmarks. Use the **G4** runtime (96 GB); the default
preset is `qwen35-2b` (`debug` is an optional ~20-min smoke test).

**What is ours.** The architecture is DEEPA (3 sheaf-delta layers : 1 attention layer; β∈[0,2], decay 0.8+0.2σ, dyadic
Householder mixer, SiLU output gate, ALiBi). Qwen3.5-2B only supplies initial weights: it is already a 3:1 hybrid, so each of
its 18 GatedDeltaNet layers is replaced by a DEEPA layer initialised from it, and its attention layers switch to ALiBi. What
DEEPA does not have (Qwen's short conv + SiLU on q/k/v, β≤1, decays below 0.8, RoPE) is removed. Measured on the real model:
removing the short conv is nearly the whole initial gap, so each DEEPA layer is first *calibrated* (ridge regression on real
activations: best linear map to Qwen's post-conv q/k/v, plus β/decay in DEEPA's parametrisation; weights only, no
architecture change). Per-layer nMSE vs the Qwen layer: 2.93 → 0.24 on held-out text. Then layer transfer at a small learning rate (3e-5 kept and
improved the calibration on the real Qwen3.5-0.8B, 0.245 → 0.17 in 30 steps; 1e-4 and above first undid it), self-distillation
from the original Qwen3.5, unified AR + block diffusion, anneal from Qwen3.5-9B.

**Budget: one run across months.** `PLANNED_UNITS` sizes the whole run (default 400 = two months of Google AI Pro's 200
units); `COLAB_UNITS` is what Colab shows as available now; `UNITS_PER_HOUR` comes from Colab's Resources panel (G4 is
reported at ~10). A probe measures real tokens/s per stage once per run and scales every stage down to fit `PLANNED_UNITS`
(never below each stage's `min_tokens`). Training stops before this session's units run out (keeping `BUDGET_RESERVE`),
saves a checkpoint, waits until it is on Drive, exports `model_snapshot.pt` (a usable model of the progress so far), then
flushes Drive and releases the GPU. Next month: same `PRESET` and `RUN_NAME`, new `COLAB_UNITS`, *Run all*; it resumes at
the exact step. Changing `PLANNED_UNITS` later re-sizes only stages that have not started. ~35 GPU-hours is enough to
*convert* Qwen3.5-2B (1.89B parameters, 1.38B non-embedding), not to pretrain.

**Multimodal.** Qwen3.5's own vision tower encodes images (384 px, 144 tokens) *and* 20.48 s audio log-mel spectrograms
(fed as a 128×2048 picture, 256 tokens, plus a learned audio-modality vector). Stages `mm_align` (audio vector + tower
merger, LM frozen) then `mm_sft` (everything, 25% text replay, block diffusion on answers). Media tokens are always clean
context. The Qwen3 preset uses a SigLIP2 trunk with per-modality stems instead.

| file | what |
|---|---|
| [`deepa1b.py`](deepa1b.py) | model (DEEPA delta layers + GQA attention), unified clean/noisy `Layout`, Qwen3.5 → DEEPA initialisation + calibration, exact Qwen3.5 reference (KD teacher), Qwen3 loader, chunked CE+KD loss, Muon, WSD, resumable shard reader, checkpoint manager (local, then Drive, atomic pointer), multi-stage `Trainer`, AR / block-diffusion / self-speculative decoding, encoder mode, lm-eval adapter |
| [`deepa_mm.py`](deepa_mm.py) | shared multimodal encoder (Qwen3.5 vision tower for images + audio; or SigLIP2 trunk with image/audio stems), log-mel front end, ChatML sample builders (caption / ASR / audio caption / Cauldron / LLaVA), resumable multi-dataset `MMStream` |
| [`deepa_data.py`](deepa_data.py) | background producer: streams HF datasets → uint32 token shards, exact token-share mixing, resumable stream positions |
| [`test_deepa1b.py`](test_deepa1b.py) | correctness tests (`python test_deepa1b.py cuda`) |
| [`build_notebook.py`](build_notebook.py) | regenerates the notebook from the four files above. **Edit the .py files, then rebuild; never edit the notebook's embedded code** |

## What the tests check (all pass on CPU and on an RTX 2000 Ada, torch 2.6, fla 0.6)
- The exact Qwen3.5 reference (GatedDeltaNet + gated partial-RoPE attention, zero-centred norms) reproduces HF exactly (tiny random model, 3.6e-7); on the real Qwen3.5-2B in bf16, CE 3.0374 vs HF 3.0356 with 98.9% argmax agreement (bf16 noise).
- Qwen3.5 → DEEPA keeps attention exactly where Qwen has it, and calibration lowers the layer-transfer gap on held-out tokens.
- Our image patchify equals Qwen's image processor bit for bit, and tower features equal HF's; audio goes through the same tower and its modality vector gets gradients.
- Unified invariance also holds with the Qwen3.5 head layout (value heads > key heads, gated attention, partial RoPE, ALiBi).
- A 3-stage `qwen35` run (calibrate + transfer → self-KD → unified) and the Qwen3.5 multimodal stages, interrupted 3 times, match uninterrupted runs.
- Loading Qwen3 weights reproduces HF logits exactly (tiny random model: 0.0 difference; real Qwen3-0.6B-Base in bf16: 0.0 difference).
- The fla chunk kernel matches the exact delta-rule reference, including read-only (β=0, log-decay=0) tokens.
- Unified pass: the clean stream equals the plain causal model (1.9e-6 with the exact kernel); noisy blocks are isolated from each other and see only earlier clean blocks (RoPE and ALiBi).
- The inference layout (prefix + one block) equals the training layout for the same block.
- Chunked CE+KD loss equals the dense reference.
- Diffusion-draft + AR-verify decoding equals greedy AR token for token.
- Loading SigLIP2 into the shared trunk reproduces HF's vision tower exactly (0.0).
- With images/audio in the prompt the clean stream still equals the causal model, media positions are never masked, and media-conditioned speculative decoding equals greedy AR.
- `MMStream` resumes exactly; a 2-stage align → SFT run with text replay learns and, interrupted 3 times, matches an uninterrupted run.
- A 3-stage run (transfer → KD → unified), interrupted 3 times with the local disk wiped each time, gives the same validation losses as an uninterrupted run. bf16 optimizer-state checkpoints resume correctly.

Also checked outside the test file: our lm-eval adapter scores match lm-eval's own HF backend on Qwen3-0.6B-Base (HellaSwag identical; ARC-Easy within 1 example in 100). Compiling the pure-PyTorch parts gives 1.24× speed with identical losses. The real Qwen3-0.6B attention-transfer loss falls 1.18 → 0.60 in 30 steps on real data.

## Not yet measured
Everything at scale: conversion quality at ~2B (the real-model numbers above are at initialisation, before any training), block-diffusion quality, image/audio quality (in particular whether one image-pretrained trunk serves audio well), speculative acceptance on a trained model, benchmark numbers. The notebook's eval cell produces those. There is also no cached (KV + delta-state) decode engine yet; generation recomputes the prefix and reports passes/token.
