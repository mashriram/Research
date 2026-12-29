"""Builds DEEPA_1B_Colab.ipynb from the tested sources in this folder (single source of truth).
usage: python build_notebook.py"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s, hidden=False):
    meta = {"cellView": "form"} if hidden else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": s.strip("\n")})
def guarded(src, keep=0):
    """Run a post-training cell only once a trained model exists (keeps *Run all* clean when a session ends early)."""
    lines = src.strip("\n").split("\n")
    body = "\n".join("    " + l if l.strip() else l for l in lines[keep:])
    return "\n".join(lines[:keep] + ["if not have_model(): print('no trained model yet: skipping this cell')", "else:", body])
def embed(fn):
    code(f"%%writefile {fn}\n" + open(os.path.join(HERE, fn)).read())

# ---------------------------------------------------------------------------------------------------------------
md(r"""
# DEEPA on Colab: one model that is a causal LM, a block-diffusion LM and a multimodal (image + audio) model

**The architecture is DEEPA; Qwen3.5 only supplies the starting weights.** DEEPA (this repo) is 3 sheaf-delta layers for
every attention layer: gated delta-rule matrix memory with β∈[0,2] (negative eigenvalues), decay 0.8+0.2σ, the dyadic
Householder local mixer (lags 1,2,4,8,16) and the SiLU output gate, with ALiBi in the attention layers. Qwen3.5-2B
(Apache-2.0) happens to use the same 3:1 plan with GatedDeltaNet layers, so it is an unusually close starting point:
**every one of its 18 GatedDeltaNet layers is replaced by a DEEPA layer**, initialised from it, and its 6 attention layers
switch to DEEPA's position encoding. What Qwen3.5 has and DEEPA does not (the short convolution and SiLU on q/k/v, β≤1,
decays below 0.8, RoPE) is removed. The training below teaches the DEEPA layers to do the job of the layers they replaced.

What the finished model does with **one set of weights**:

* **Causal LM (AR mode):** normal next-token generation. The delta layers keep a fixed-size state, so decode cost stays flat as context grows.
* **Block-diffusion LM:** fills a block of 16 tokens in a few parallel passes. Combined with AR verification
  (draft → verify, lossless for greedy decoding) it emits several tokens per forward pass.
* **Block-bidirectional encoder:** the same weights in "noisy stream" mode see their whole block in both directions.
* **Images and audio through one shared encoder:** Qwen3.5's own vision tower encodes images *and* audio spectrograms
  (research note 9).

**How to use it:** pick the **G4** runtime (96 GB). Keep `PRESET="qwen35-2b"` (optionally run `debug` first as a ~20-min
smoke test), enter the units Colab shows as available now (`COLAB_UNITS`), the units you plan to spend on the whole
run across months (`PLANNED_UNITS`) and the GPU's units/hour, and *Runtime → Run all*. The probe sizes the run for
`PLANNED_UNITS`; training stops by itself, safely saved on Drive, before this session's units run out.
**After any disconnect, or next month, run all again** with the same `PRESET` and `RUN_NAME`: every cell is idempotent and
training resumes from Drive at the exact step.

---

## Read this first: what "beat a 14B model" can and cannot mean here

**Budget arithmetic.** A few hundred Colab units is a few dozen GPU-hours. Qwen3.5 was trained on tens of trillions of tokens; no
architecture lets a ~2B model re-learn that on this budget, and no ~2B model beats a 14B model *across the board*. Anyone
claiming otherwise is mistaken.

**What this plan does instead.** Each item is achievable at this budget:

1. **Inherit the knowledge instead of re-learning it.** Start from a pretrained model and convert it (LoLCATs, Mamba-in-the-Llama,
   RADLADS and Jet-Nemotron all do variants of this). Converting GatedDeltaNet → DEEPA is a much smaller step than attention → DEEPA.
2. **Win where DEEPA has a measured structural edge.** From this repo's benchmarks: decode 2.0–4.4× faster at batch 32 (#16);
   4× more concurrent users on 8 GB (#17); length extrapolation stable to 16× (#6); parity and S3 state tracking solved where
   Transformers fail (#20, #21).
3. **Several tokens per forward pass.** Block diffusion plus self-speculative verification, with output identical to greedy AR.
4. **Narrow-domain wins via a bigger teacher.** The anneal stage distills from Qwen3.5-9B (same tokenizer) on math/code/
   instruction data. That is a *domain* win, paid for with breadth.

The eval cell scores your model, the original Qwen3.5 and a 14B reference **with the same harness and settings**, so any
"beats 14B" claim is measured, not assumed.

**Size.** DEEPA initialised from Qwen3.5-2B has 1.88B parameters, of which 0.51B is the (tied) embedding table for the
248k-token vocabulary: ~1.4B non-embedding, the "1B class". `qwen35-0.8b` is the cheap variant; `qwen35-4b` starts closer to
14B-level scores but costs ~2× per token.
""")

md(r"""
## Budget: units per month, one run across months

Colab bills compute units per hour, and the rate depends on the GPU (the Resources panel shows it). G4 (RTX PRO 6000
Blackwell, 96 GB) is reported at about 10 units/hour, so Google AI Pro's 200 units/month is about 20 GPU-hours a month, far
less than the full recipe below. Three settings handle this:

* `PLANNED_UNITS`: what the **whole run** may spend, across months (default 400 = this month + next). The probe measures
  real tokens/s for every stage and shrinks all stages proportionally to fit, never below each stage's `min_tokens`. The
  fitted recipe is saved with the run.
* `COLAB_UNITS`: what Colab shows as **available right now**. Training stops by itself before these run out (keeping
  `BUDGET_RESERVE` for the eval cells), saves a checkpoint, waits until it is on Drive, and exports `model_snapshot.pt`, a
  usable model of the progress so far.
* Next month: open the notebook, keep `PRESET` and `RUN_NAME`, set `COLAB_UNITS` to the new balance, *Run all*. It resumes at
  the exact step. If you can spend more (or less) than planned, change `PLANNED_UNITS`: stages not started yet are re-sized;
  finished and running stages are kept as they are.

In practice for `qwen35-2b` at ~35 GPU-hours (400 units): roughly 0.05B transfer, 0.3–0.8B KD, 0.1–0.4B unified, a short
anneal, plus small multimodal stages. That is a reasonable budget for *conversion*; it is **not** a budget for teaching new knowledge. If the
fitter warns that even the minimums don't fit, use `qwen35-0.8b` or `MULTIMODAL=False`. With 2 TB of Drive,
`KEEP_SHARDS=True` keeps the tokenized data so restarts and ablations reuse it.

## The full plan (preset `qwen35-2b`; the budget fitter scales these down)

| Stage | What it does | Tokens | Trainable | Teacher | Rough H100 time* |
|---|---|---|---|---|---|
| 0 · data | background process streams + tokenizes the data mixes into resumable shards on Drive | — | — | — | runs alongside |
| 1 · `transfer` | calibrate each DEEPA layer from its Qwen layer (ridge regression on real activations, research note 1), then train it to reproduce that layer (layer-local MSE on Qwen's own hidden states) | 0.3B | the 18 DEEPA layers only | the original GatedDeltaNet, in-layer | 3–5 h |
| 2 · `kd` | end-to-end self-distillation in AR mode: (1−w)·CE + w·KL(teacher‖student) | 5B | everything | the original Qwen3.5 | 3–4 days |
| 3 · `unified` | AR + block diffusion (block 16, clipped mask rate 0.3–0.8) in one pass, with KD | 3B clean (6B positions) | everything | the original Qwen3.5 | 3–4 days |
| 4 · `anneal` | unified training on a high-quality math/code/instruction mix; LR decays to 10% | 1B | everything | Qwen3.5-9B (4B on 40 GB GPUs) | 1.5–2 days |
| 5 · `mm_align` | captions (COCO, CC3M) + speech transcripts (LibriSpeech) + sound captions (Clotho) through the vision tower | 0.1B | audio-modality vector + tower merger only | — | 2–4 h |
| 6 · `mm_sft` | image/audio instruction data (The Cauldron VQA/chart/doc subsets, captions, ASR) + 25% text replay; block diffusion kept on answers | 0.2B | everything (tower at a lower LR) | — | 4–8 h |

\*From FLOP counts at ~35% utilisation; the **probe cell** measures real throughput on your GPU. Each stage saves a bf16
export, so you get a usable model after every stage, not only at the end.
""")

md(r"""
## Research basis for each decision

Labels: **[ours]** = measured in this repo (see `hsnlm/benchmarks/README.md`); **[lit]** = reported in published work, not
re-verified here; **[hypothesis]** = new in this notebook, tested for correctness but not yet at scale.

**1. Convert, don't pretrain; start from the closest model.** [lit] LoLCATs converted Llama-3-8B to linear attention via
attention transfer plus a small fine-tune; Mamba-in-the-Llama initialised recurrent layers from attention weights; RADLADS
converted Qwen2.5 to linear-attention RNNs with well under 1B tokens. Same three steps here: initialise → layer-local
transfer → end-to-end KD. [ours, measured on the real Qwen3.5-2B] The mapping GatedDeltaNet → DEEPA is 1:1 for the
projections, the output gate (DEEPA's SiLU gate *is* Qwen's gated-norm gate) and the output norm. Ablating the remaining
differences one at a time on real text (per-layer normalised MSE vs the Qwen layer, mean over 18 layers): DEEPA's dyadic
branch costs ~0 (it starts near-silent), re-parametrising β and decay into DEEPA's ranges costs ~0.5, DEEPA's 0.8 decay floor
~0.05, and **removing Qwen's short convolution + SiLU on q/k/v accounts for almost all the rest** (2.3 → 0.000 when restored).
DEEPA has no such convolution (q/k token shift was tested and rejected, `DEEPA_V2_ABLATION.md`), so it is not added back.
Instead each DEEPA layer is *calibrated*: a ridge regression on ~130k real tokens finds the best linear map from the layer
input to what Qwen's conv+SiLU produces, and fits β/decay in DEEPA's parametrisation. This changes weights only, never
the architecture, and cut the gap from 2.93 to 0.24 on held-out text (12×) before any gradient step. Because the layers
start this close, transfer uses a small learning rate: on the real Qwen3.5-0.8B (32k-token batches) lr 1e-4 first undid the
calibration (0.245 → 2.2 after 5 steps), lr 3e-5 kept it and improved it (0.245 → 0.17 in 30 steps). `"uniform"` keeps
attention exactly where Qwen3.5 has it (every 4th layer), which is also the DEEPA default.

**2. The DEEPA layer and the 3:1 ratio.** [ours] Every 3:1 ALiBi-DEEPA result below comes from 3 seeds unless noted. It beat pure ALiBi
on enwik8 at the Chinchilla horizon (0.7794 vs 0.7863 bpb, 3/3 seeds) and won at 4/4 parameter scales (2M→38M). It reached
RoPE-GPT's quality with 42% fewer tokens (#4) and won on code, Hindi and speech. The negative eigenvalues (β∈[0,2]) are what
make parity learnable (#21, a causal control). **Caveat:** all of that is from-scratch at ≤38M parameters. This notebook is
the first test at ~2B and via conversion. The ablated-and-rejected variants (multiscale decay init, post-norm, q/k token
shift, other ratios) are left out deliberately (`DEEPA_V2_ABLATION.md`).

**3. Unified AR + block diffusion.** [lit] BD3-LM interpolates between AR and diffusion with block-causal masking and
showed that clipping the mask rate cuts gradient variance. AR→block-diffusion adaptation works from pretrained AR weights
with short runs (e.g. SDAR, Fast-dLLM v2). Draft-in-diffusion / verify-in-AR within one model is the TiDAR idea. [ours]
`RESEARCH_V2.md` §3 made the decision: train AR first, convert to block diffusion on a small share of the budget.
[hypothesis] **The new piece is exact block diffusion inside recurrent delta layers.** Each noisy block is placed right after
the clean prefix it may see, and noisy tokens get β=0 and log-decay=0, so they *read* the recurrent state without
*writing* it. A bidirectional read over their own block (O(16²)) is added on top. This needs no custom kernel. The test suite
checks that the clean stream is unchanged by the noisy tokens (to 1.9e-6 with the exact kernel), that noisy blocks are isolated,
and that diffusion-draft + AR-verify decoding equals greedy AR exactly. Whether block quality is good at ~2B is what
`val_ce_bd@t.5` in the logs tells you.

**4. Distillation everywhere.** [lit] Logit distillation is the standard way small models recover quality cheaply (Gemma
2/3 small models, MiniPLM, and the conversion papers above). Stages 2–3 use the original Qwen3.5 as teacher (self-distillation), to
recover from the conversion; with the post-trained Qwen3.5-2B as start *and* teacher, its instruction following and reasoning
format are what the student is pulled towards. Stage 4 uses a bigger same-tokenizer teacher (Qwen3.5-9B) on the anneal domains.

**5. Optimizer.** [lit] Moonlight reported large compute-efficiency gains for Muon in *pretraining*, but weaker gains when
fine-tuning a model that was pretrained with AdamW. Hence AdamW for the conversion presets and Muon (Moonlight scaling, so
AdamW learning rates carry over) for `scratch-1b`. Newly added DEEPA parameters get a higher learning rate (`new_lr_mult`).

**6. Schedule.** [lit] Warmup-Stable-Decay (MiniCPM, also used in OLMo 2-style mid-training) can be extended or stopped
at any step, which suits preemptible compute. The final decay runs on the highest-quality data (the `anneal` mix).

**7. Data.** FineWeb-Edu, FineMath-4+, OpenCoder's FineWeb code corpus, Cosmopedia-v2, SmolTalk and OpenMathInstruct-2.
All were checked to exist, be ungated and have the expected fields (Dec 2026). Mixing is by *tokens* and deterministic.

**9. Shared multimodal encoder.** [lit] The Audio Spectrogram Transformer showed that an *image*-pretrained ViT transfers
to audio spectrograms (a grey "picture" through the RGB patch filters, position embeddings interpolated to the spectrogram
grid). Qwen3.5 ships its own vision tower, already aligned with its LM and able to take any aspect ratio, so that ONE tower
encodes both: images at 384 px (144 tokens) and 20.48 s log-mel spectrograms as a 128×2048 picture (256 tokens, enough for
every LibriSpeech utterance), plus a zero-initialised audio-modality vector after the shared patch conv. Qwen3.5's own
`<|audio_start|>`/`<|audio_pad|>` tokens mark audio in the text. LLaVA-style training follows: align with the LM frozen,
then instruction-tune everything with text replay. [ours, tested] Our image patchify reproduces Qwen's image processor bit
for bit and the tower output equals HF's; media tokens are always clean context (never masked or predicted), so the unified
AR/diffusion guarantees still hold with images and audio in the prompt. [hypothesis] Whether an image tower serves audio as
well as a dedicated audio encoder at this size is open; the demo cell shows a transcription next to its reference. (The
`convert-qwen3-1.7b` preset uses a SigLIP2 trunk with per-modality stems instead.)

**10. Position encoding: ALiBi (DEEPA's).** The attention layers use ALiBi, the DEEPA winner (extrapolation stable to 16×,
#6). Qwen3.5 applies RoPE to only a quarter of each attention head's dimensions (the rest are already position-free) and the
delta layers carry no position encoding at all, so switching to ALiBi is a small change for this base. `POSENC="rope"` keeps
Qwen's partial RoPE as an ablation (your benchmarks: RoPE-DEEPA tied ALiBi-DEEPA on code, 1.1450 vs 1.1416, and beat it on
pixels, 3.947 vs 4.438). With images, RoPE mode uses 1-D positions, not Qwen's 3-D ones.

**8. Colab survival** [ours, tested]. Checkpoints save to local NVMe in seconds, then copy to Drive in a background thread.
A `LATEST.json` pointer is written only after the copy completes, so a run can never resume from a half-written file. Model,
optimizer, LR step, data position and RNG state are all saved. The test suite runs a 3-stage training interrupted 3 times,
with the local disk wiped each time (a new Colab VM), and gets **identical** validation losses to an uninterrupted run.
The tokenizer process saves its stream position after every shard and resumes exactly.
""")

# ---------------------------------------------------------------------------------------------------------------
md("## 0 · Setup: GPU check, Drive, packages")
md(r"""
**Drive.** Checkpoints live on Google Drive so they survive the VM. The cell uses Colab's own `drive.mount` by default. If
that fails with *"Access blocked: Authorization Error"* / *"credential propagation was unsuccessful"* (an open, account-specific
Colab bug, googlecolab/colabtools#5944), use **rclone** instead; it does not use Colab's sign-in at all:
1. On your own computer: install rclone (https://rclone.org/install/), run `rclone config` → `n` (new remote) → name `gdrive`
   → storage `drive` → leave client id/secret empty → scope `1` (full access) → defaults → *auto config: yes* (a browser opens:
   sign in with the Google account whose Drive you want) → not a shared drive → `y` → `q`.
2. Print the config: `rclone config show gdrive` and copy everything it prints, including the `[gdrive]` line.
3. In Colab: key icon (left sidebar) → *Add new secret* → name `RCLONE_CONF`, value = what you copied → enable *Notebook access*.
The cell then mounts your Drive at the same path with rclone, and the rest of the notebook is unchanged. The secret is a
token for your whole Drive: never paste it into a cell, a file or a shared notebook.
""")
code(r"""
import subprocess, sys, os, time, json, configparser
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
import torch   # check the GPU first, before any sign-in
assert torch.cuda.is_available(), "Runtime -> Change runtime type -> G4 GPU (96 GB, recommended for qwen35-2b; A100/L4: use qwen35-0.8b)"
cap = torch.cuda.get_device_capability()
assert cap >= (8, 0), f"needs bf16 + Triton kernels (Ampere or newer); this GPU is sm{cap[0]}{cap[1]} (T4 is not supported)"
print(torch.__version__, torch.cuda.get_device_name(0))

try:
    from google.colab import drive, userdata
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
    print("not running in Colab: using local paths")
DRIVE_MODE = None
def secret(name):
    try: return userdata.get(name)
    except Exception: return None
if IN_COLAB and (os.path.ismount("/content/drive/MyDrive") or os.path.ismount("/content/drive")):
    DRIVE_MODE = globals().get("DRIVE_MODE_SET", "colab"); print("Drive already mounted")
elif IN_COLAB and secret("RCLONE_CONF"):
    conf_txt = secret("RCLONE_CONF")
    os.makedirs("/root/.config/rclone", exist_ok=True)
    with open("/root/.config/rclone/rclone.conf", "w") as f: f.write(conf_txt)
    os.chmod("/root/.config/rclone/rclone.conf", 0o600)
    cp = configparser.ConfigParser(); cp.read_string(conf_txt); REMOTE = cp.sections()[0]
    if subprocess.run(["which", "rclone"], capture_output=True).returncode:
        !apt-get -qq install -y fuse3 > /dev/null 2>&1
        !cd /tmp && curl -fsSLO https://downloads.rclone.org/rclone-current-linux-amd64.zip && unzip -qo rclone-current-linux-amd64.zip && cp rclone-*-linux-amd64/rclone /usr/local/bin/ && chmod 755 /usr/local/bin/rclone
    os.makedirs("/content/drive/MyDrive", exist_ok=True)
    subprocess.run(["rclone", "mount", f"{REMOTE}:", "/content/drive/MyDrive", "--daemon", "--vfs-cache-mode", "writes",
                    "--vfs-write-back", "5s", "--dir-cache-time", "30s", "--drive-chunk-size", "256M",
                    "--rc", "--rc-no-auth", "--log-file", "/content/rclone.log", "--log-level", "NOTICE"], check=True)
    for _ in range(60):
        if os.path.ismount("/content/drive/MyDrive"): break
        time.sleep(1)
    assert os.path.ismount("/content/drive/MyDrive"), "rclone mount failed: see /content/rclone.log"
    DRIVE_MODE = DRIVE_MODE_SET = "rclone"; print(f"Drive mounted with rclone (remote '{REMOTE}')")
elif IN_COLAB:
    try:
        drive.mount("/content/drive"); DRIVE_MODE = "colab"
    except Exception as e:
        raise RuntimeError("Colab could not mount Drive (a known account-specific Colab bug). Use the rclone option described "
                           "above this cell: add the RCLONE_CONF secret, then run this cell again.") from e

def flush_drive():
    # make sure everything written to Drive is uploaded before the VM goes away
    if DRIVE_MODE == "colab":
        drive.flush_and_unmount()
    elif DRIVE_MODE == "rclone":
        for _ in range(4 * 3600):
            r = subprocess.run(["rclone", "rc", "vfs/stats"], capture_output=True, text=True)
            try: dc = json.loads(r.stdout)["diskCache"]; busy = dc["uploadsInProgress"] + dc["uploadsQueued"]
            except Exception: busy = 0
            if not busy: break
            if _ % 60 == 0: print(f"waiting for {busy} Drive upload(s)...")
            time.sleep(1)
        if subprocess.run(["fusermount3", "-u", "/content/drive/MyDrive"]).returncode:
            subprocess.run(["fusermount", "-u", "/content/drive/MyDrive"])
        print("Drive uploads complete")

!pip -q install -U flash-linear-attention datasets transformers lm-eval matplotlib soundfile pillow
try:
    import transformers.models.qwen3_5   # Qwen3.5 support (vision tower + reference checks)
except ImportError as e:
    raise RuntimeError("this transformers version has no Qwen3.5 support: restart the runtime after the pip install") from e
if secret("HF_TOKEN"): os.environ["HF_TOKEN"] = secret("HF_TOKEN")   # optional: raises HF download rate limits
""")

md(r"""
## 1 · Configuration
Edit here only. `PRESET`: **`qwen35-2b`** (recommended), `qwen35-0.8b` (cheaper), `qwen35-4b` (stronger start, ~2× cost),
`convert-qwen3-1.7b` (the earlier attention → DEEPA conversion from Qwen3), `scratch-1b` (DEEPA from random init: a research
baseline), or `debug` (whole pipeline with tiny token counts on Qwen3.5-0.8B; optional smoke test; the correctness tests run anyway on the first session of a new run).
`BASE`: `post-trained` starts from (and distills from) the instruction-tuned Qwen3.5, keeping its chat/reasoning behaviour;
`base` uses the `-Base` checkpoint (cleaner for research, weaker at chat).
""")
code(r'''
#@title Configuration
PRESET = "qwen35-2b"  #@param ["debug", "qwen35-2b", "qwen35-0.8b", "qwen35-4b", "convert-qwen3-1.7b", "scratch-1b"]
BASE = "post-trained"  #@param ["post-trained", "base"]
RUN_NAME = ""  #@param {type:"string"}
#@markdown `RUN_NAME` empty = `deepa1b-<preset>`. Keep it the same to resume a run (next session, next month).
DRIVE_ROOT = "/content/drive/MyDrive/deepa1b"  #@param {type:"string"}
#@markdown **Budget.** Read *units/hour* for your GPU from Colab's Resources panel (top right, RAM/Disk widget).
#@markdown `COLAB_UNITS` = available now (this session stops before they run out); `PLANNED_UNITS` = the whole run, across months.
COLAB_UNITS = 200  #@param {type:"number"}
PLANNED_UNITS = 400  #@param {type:"number"}
UNITS_PER_HOUR = 10  #@param {type:"number"}
BUDGET_RESERVE = 0.15  #@param {type:"number"}
#@markdown **Model.**
MULTIMODAL = True  #@param {type:"boolean"}
POSENC = "alibi"  #@param ["alibi", "rope"]
PATTERN = "uniform"  #@param ["uniform", "longrange"]
ANNEAL_TEACHER = "auto"  #@param ["auto", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-9B-Base"]
#@markdown **Session.**
SESSION_MINUTES = 0  #@param {type:"integer"}
CKPT_MINUTES = 30  #@param {type:"integer"}
KEEP_SHARDS = True  #@param {type:"boolean"}
RUN_TESTS = True  #@param {type:"boolean"}
RUN_PROBE = True  #@param {type:"boolean"}

import os, json, time, torch
T_SESSION = globals().setdefault("T_SESSION", time.time())   # session clock for the unit budget (kept if this cell re-runs)
PLANNED_UNITS = max(PLANNED_UNITS, COLAB_UNITS)
RUN_NAME = RUN_NAME.strip() or f"deepa1b-{PRESET}" + ("-base" if BASE == "base" else "")
if not os.path.isdir("/content/drive"): DRIVE_ROOT = os.path.abspath("deepa1b_runs")
MEM = torch.cuda.get_device_properties(0).total_memory / 1e9
SCALE = 1.0 if MEM > 70 else 0.5 if MEM > 35 else 0.25      # micro-batch scaling; global batch unchanged (more accumulation)
mb = lambda n: max(1, int(n * SCALE))
LOSS_CHUNK = 1024 if MEM > 35 else 256   # tokens per logits chunk: 1024 x 248k vocab x fp32 = 1.0 GB per tensor
Q35 = lambda size: f"Qwen/Qwen3.5-{size}" + ("-Base" if BASE == "base" else "")
QWEN3 = PRESET in ("convert-qwen3-1.7b", "scratch-1b")
if ANNEAL_TEACHER == "auto":
    ANNEAL_TEACHER = ("Qwen/Qwen3-8B-Base" if MEM > 70 else "Qwen/Qwen3-1.7B-Base") if QWEN3 else \
                     (Q35("9B") if MEM > 70 else Q35("4B") if MEM > 35 else None)   # None = the run's own base
# Qwen3.5 (all sizes share the tokenizer): 248,077 tokens -> row 248077 is free for [MASK]. Qwen3: 151,669 -> 151669.
TOKENIZER, MASK_ID = ("Qwen/Qwen3-1.7B-Base", 151669) if QWEN3 else (Q35("2B"), 248077)

# ---- text data mixes (weights are token shares) -------------------------------------------------------------
MAIN_MIX = [
  {"name": "fineweb_edu", "path": "HuggingFaceFW/fineweb-edu", "config": "sample-100BT", "format": "text", "field": "text", "weight": 0.50},
  {"name": "code",        "path": "OpenCoder-LLM/opc-fineweb-code-corpus", "format": "text", "field": "text", "weight": 0.15},
  {"name": "finemath",    "path": "HuggingFaceTB/finemath", "config": "finemath-4plus", "format": "text", "field": "text", "weight": 0.15},
  {"name": "cosmopedia",  "path": "HuggingFaceTB/smollm-corpus", "config": "cosmopedia-v2", "format": "text", "field": "text", "weight": 0.15},
  {"name": "smoltalk",    "path": "HuggingFaceTB/smoltalk", "config": "all", "format": "chat", "field": "messages", "weight": 0.05},
]
ANNEAL_MIX = [   # highest-quality / target-domain data for the final LR decay
  {"name": "finemath",    "path": "HuggingFaceTB/finemath", "config": "finemath-4plus", "format": "text", "field": "text", "weight": 0.25},
  {"name": "omi2",        "path": "nvidia/OpenMathInstruct-2", "split": "train_5M", "format": "qa", "q_field": "problem", "a_field": "generated_solution", "weight": 0.20},
  {"name": "code",        "path": "OpenCoder-LLM/opc-fineweb-code-corpus", "format": "text", "field": "text", "weight": 0.20},
  {"name": "smoltalk",    "path": "HuggingFaceTB/smoltalk", "config": "all", "format": "chat", "field": "messages", "weight": 0.15},
  {"name": "fineweb_edu", "path": "HuggingFaceFW/fineweb-edu", "config": "sample-100BT", "format": "text", "field": "text", "weight": 0.20},
]
# ---- multimodal mixes (weights are sample shares). Check each dataset's licence for your use (some are non-commercial).
# encoder = the base checkpoint itself for Qwen3.5 (its vision tower: 144 tokens/image at 384 px); SigLIP2 for Qwen3.
# audio: 20.48 s -> 256 tokens/clip (fits every LibriSpeech utterance; 10.24 s fit only 20%)
MM_ENCODER = None   # set below from the preset
MM_TRAIN = dict(qwen35=dict(align=["mm.aud_mod", "mm.vis.merger"], align_lr=2e-4,
                            sft_mult={"mm.aud_mod": 50.0, "mm.vis.merger": 2.0, "mm.vis.": 0.5}),
                siglip=dict(align=["mm.aud_stem", "mm.aud_pos", "mm.mod", "mm.merger"], align_lr=1e-3,
                            sft_mult={"mm.merger": 50.0, "mm.aud": 10.0, "mm.mod": 10.0, "mm.": 2.5}))
MM_MIXES = {
  "mm_align": [   # learn the shared projector + audio stem: captions and transcripts
    {"name": "coco",   "path": "jxie/coco_captions", "format": "caption", "media_field": "image", "text_field": "caption", "weight": 0.25},
    {"name": "cc3m",   "path": "pixparse/cc3m-wds", "format": "caption", "media_field": "jpg", "text_field": "txt", "weight": 0.30},
    {"name": "asr",    "path": "openslr/librispeech_asr", "config": "clean", "split": "train.360", "format": "asr", "media_field": "audio", "text_field": "text", "weight": 0.30},
    {"name": "clotho", "path": "CLAPv2/Clotho", "format": "audiocap", "media_field": "audio", "text_field": "text", "weight": 0.15},
  ],
  "mm_sft": [     # instruction following over images and audio
    {"name": "vqav2",   "path": "HuggingFaceM4/the_cauldron", "config": "vqav2", "format": "cauldron", "weight": 0.15},
    {"name": "aokvqa",  "path": "HuggingFaceM4/the_cauldron", "config": "aokvqa", "format": "cauldron", "weight": 0.05},
    {"name": "chartqa", "path": "HuggingFaceM4/the_cauldron", "config": "chartqa", "format": "cauldron", "weight": 0.08},
    {"name": "docvqa",  "path": "HuggingFaceM4/the_cauldron", "config": "docvqa", "format": "cauldron", "weight": 0.08},
    {"name": "textvqa", "path": "HuggingFaceM4/the_cauldron", "config": "textvqa", "format": "cauldron", "weight": 0.07},
    {"name": "ai2d",    "path": "HuggingFaceM4/the_cauldron", "config": "ai2d", "format": "cauldron", "weight": 0.05},
    {"name": "scienceqa","path": "HuggingFaceM4/the_cauldron", "config": "scienceqa", "format": "cauldron", "weight": 0.05},
    {"name": "coco",    "path": "jxie/coco_captions", "format": "caption", "media_field": "image", "text_field": "caption", "weight": 0.12},
    {"name": "asr",     "path": "openslr/librispeech_asr", "config": "clean", "split": "train.360", "format": "asr", "media_field": "audio", "text_field": "text", "weight": 0.20},
    {"name": "clotho",  "path": "CLAPv2/Clotho", "format": "audiocap", "media_field": "audio", "text_field": "text", "weight": 0.15},
  ],
}

# ---- stage recipes ----------------------------------------------------------------------------------------------
# min_tokens: floor kept when the budget fitter shrinks a run (a stage below it is not worth running)
def mm_stages(scale_tokens=1.0, batch_div=1, enc="qwen35"):
    t = lambda x: x * scale_tokens; bt = lambda x, seq: max(x // batch_div, seq); mt = MM_TRAIN[enc]
    return [
      dict(name="mm_align", kind="mm", tokens=t(0.1e9), min_tokens=t(0.02e9), seq=512, micro_bs=mb(16), batch_tokens=bt(2**17, 512),
           lr=mt["align_lr"], optimizer="adamw", wd=0.0, warmup=50, decay_frac=0.2, mix="mm_align",
           train=mt["align"]),                                                   # tower trunk + LM frozen
      dict(name="mm_sft", kind="mm", tokens=t(0.2e9), min_tokens=t(0.04e9), seq=1024, micro_bs=mb(4), batch_tokens=bt(2**18, 1024),
           lr=2e-5, lr_mult=mt["sft_mult"], optimizer="adamw", wd=0.1,
           warmup=50, decay_frac=0.3, mix="mm_sft", text_mix="anneal", text_frac=0.25,             # 25% text replay vs forgetting
           block=16, t_lo=0.3, t_hi=0.8, bd_w=0.5),                                                # keep block diffusion on answers
    ]

def convert_stages(hf, scale_tokens=1.0, seq=2048, anneal_teacher=None, batch_div=1, enc="qwen35"):
    t = lambda x: x * scale_tokens
    bt = lambda x: max(x // batch_div, seq)
    # Qwen3.5 -> DEEPA starts calibrated (research note 1): on the real model, transfer at lr 1e-3 or 1e-4 first destroyed
    # the calibration (layer nMSE 0.245 -> 2.2 after 5 steps), 3e-5 kept and improved it (0.245 -> 0.17 in 30 steps).
    # Qwen3 attention -> DEEPA starts far away and needs the large rate.
    q35 = enc == "qwen35"
    st = [
      dict(name="transfer", kind="transfer", tokens=t(0.3e9), min_tokens=t(0.03e9), seq=seq, micro_bs=mb(16), batch_tokens=bt(2**18),
           lr=3e-5 if q35 else 1e-3, optimizer="adamw", wd=0.0, warmup=50, decay_frac=0.2, mix="main"),
      dict(name="kd", kind="lm", tokens=t(5e9), min_tokens=t(0.3e9), seq=seq, micro_bs=mb(8), batch_tokens=bt(2**19),
           lr=1e-4, new_lr_mult=1.0 if q35 else 3.0, optimizer="adamw", wd=0.1, warmup=200, decay_frac=0.1, mix="main",
           teacher=hf, kd_w=0.8, kd_T=1.0),
      dict(name="unified", kind="unified", tokens=t(3e9), min_tokens=t(0.2e9), seq=seq, micro_bs=mb(4), batch_tokens=bt(2**18),
           lr=5e-5, new_lr_mult=1.0 if q35 else 2.0, optimizer="adamw", wd=0.1, warmup=200, decay_frac=0.1, mix="main",
           block=16, t_lo=0.3, t_hi=0.8, bd_w=1.0, teacher=hf, kd_w=0.5),
      dict(name="anneal", kind="unified", tokens=t(1e9), min_tokens=t(0.05e9), seq=seq, micro_bs=mb(2), batch_tokens=bt(2**18),
           lr=5e-5, optimizer="adamw", wd=0.1, warmup=50, decay_frac=1.0, min_lr_frac=0.1, mix="anneal",
           block=16, t_lo=0.3, t_hi=0.8, bd_w=1.0, teacher=anneal_teacher or hf, kd_w=0.7),
    ]
    return st + (mm_stages(scale_tokens, batch_div, enc) if MULTIMODAL else [])

SCRATCH_MODEL = dict(vocab=151936, dim=2048, n_layers=16, n_heads=16, n_kv_heads=8, head_dim=128, mlp_hidden=6144,
                     pattern="ddda" * 4, posenc="alibi", qk_norm=True, tie_embeddings=True)   # ALiBi-hybrid (DEEPA winner)

PRESETS = {
  "debug": dict(init="qwen35", hf_init=Q35("0.8B"), shard_mtok=8,
                stages=convert_stages(Q35("0.8B"), scale_tokens=0.002, seq=1024, anneal_teacher=Q35("0.8B"), batch_div=8),
                eval_every=50, ckpt_minutes=5),
  "qwen35-2b": dict(init="qwen35", hf_init=Q35("2B"), shard_mtok=64,
                    stages=convert_stages(Q35("2B"), anneal_teacher=ANNEAL_TEACHER)),
  "qwen35-0.8b": dict(init="qwen35", hf_init=Q35("0.8B"), shard_mtok=64,
                      stages=convert_stages(Q35("0.8B"), anneal_teacher=ANNEAL_TEACHER)),
  "qwen35-4b": dict(init="qwen35", hf_init=Q35("4B"), shard_mtok=64,
                    stages=convert_stages(Q35("4B"), anneal_teacher=ANNEAL_TEACHER)),
  "convert-qwen3-1.7b": dict(init="convert", hf_init="Qwen/Qwen3-1.7B-Base", shard_mtok=64,
                             stages=convert_stages("Qwen/Qwen3-1.7B-Base", anneal_teacher=ANNEAL_TEACHER, enc="siglip")),
  "scratch-1b": dict(init="scratch", hf_init=None, shard_mtok=64, model_cfg=SCRATCH_MODEL, stages=[
      dict(name="pretrain", kind="lm", tokens=20e9, min_tokens=2e9, seq=2048, micro_bs=mb(8), batch_tokens=2**20, lr=1e-3,
           optimizer="muon", wd=0.1, warmup=1000, decay_frac=0.2, mix="main", teacher="Qwen/Qwen3-1.7B-Base", kd_w=0.5),
      dict(name="unified", kind="unified", tokens=3e9, min_tokens=0.2e9, seq=2048, micro_bs=mb(4), batch_tokens=2**19, lr=5e-4,
           optimizer="muon", wd=0.1, warmup=200, decay_frac=0.1, mix="main", block=16, t_lo=0.3, t_hi=0.8, bd_w=1.0),
      dict(name="anneal", kind="unified", tokens=1e9, min_tokens=0.05e9, seq=2048, micro_bs=mb(2), batch_tokens=2**19, lr=5e-4,
           optimizer="muon", wd=0.1, warmup=50, decay_frac=1.0, mix="anneal", block=16, t_lo=0.3, t_hi=0.8,
           teacher=ANNEAL_TEACHER, kd_w=0.5)] + (mm_stages(enc="siglip") if MULTIMODAL else [])),
}
P = PRESETS[PRESET]
for _s in P["stages"]: _s.setdefault("loss_chunk", LOSS_CHUNK)
MM_ENCODER = dict(encoder=P["hf_init"] if P["init"] == "qwen35" else "google/siglip2-base-patch16-224", audio_seconds=20.48, n_mels=128)
RUN_DIR = f"{DRIVE_ROOT}/runs/{RUN_NAME}"
R = dict(preset=PRESET, base=BASE, init=P["init"], hf_init=P["hf_init"], pattern=PATTERN, mask_id=MASK_ID, stages=P["stages"],
         model_cfg=P.get("model_cfg"), model_over={"posenc": POSENC}, tokenizer=TOKENIZER, calibrate_tokens=2 ** 17,
         mm=MM_ENCODER, mm_mixes=MM_MIXES, data_root=f"{RUN_DIR}/data", drive_dir=RUN_DIR,
         local_dir=f"/content/ckpt/{RUN_NAME}" if os.path.isdir("/content") else f"{RUN_DIR}_local",
         cache_dir="/content/shard_cache" if os.path.isdir("/content") else f"{RUN_DIR}_cache",
         log_every=20, eval_every=P.get("eval_every", 500), ckpt_minutes=P.get("ckpt_minutes", CKPT_MINUTES),
         val_batches=8, seed=0, compile=True, ckpt_opt_dtype="bf16")
TEXT_MIXES = {"main": MAIN_MIX, "anneal": ANNEAL_MIX}
text_mixes_used = sorted({s["mix"] for s in R["stages"] if s["kind"] != "mm"} | {s["text_mix"] for s in R["stages"] if s.get("text_mix")})
os.makedirs(RUN_DIR, exist_ok=True)
saved = f"{RUN_DIR}/run_config.json"
if os.path.exists(saved):   # a run keeps its recipe (incl. budget fitting) across sessions; change RUN_NAME to start a new one
    old = json.load(open(saved))
    if (old.get("preset"), old.get("base")) not in ((PRESET, BASE), (None, None)):
        raise ValueError(f"run '{RUN_NAME}' was started with PRESET={old.get('preset')!r} BASE={old.get('base')!r}; "
                         "set those back to resume it, or choose a new RUN_NAME")
    if old["stages"] != json.loads(json.dumps(R["stages"])): print("NOTE: using the recipe saved when this run started")
    for k in ("stages", "pattern", "model_over", "budget_fitted"):
        if k in old: R[k] = old[k]
json.dump(R, open(saved, "w"), indent=1)
print(f"preset={PRESET} GPU={torch.cuda.get_device_name(0)} ({MEM:.0f} GB, micro-batch scale {SCALE}) run dir={RUN_DIR}")
HAS_CKPT = any(os.path.exists(f"{d}/LATEST.json") for d in (RUN_DIR, R["local_dir"]))
if UNITS_PER_HOUR:
    print(f"budget: this session {COLAB_UNITS} units = {COLAB_UNITS / UNITS_PER_HOUR:.1f} GPU-hours; "
          f"whole run {PLANNED_UNITS} units = {PLANNED_UNITS / UNITS_PER_HOUR:.1f} GPU-hours  (reserve {BUDGET_RESERVE:.0%})")
else:
    print("budget: set UNITS_PER_HOUR (Colab Resources panel) so the run is sized to your units and stops before they run out")
print("resuming an existing run" if HAS_CKPT else "new run")
for s in R["stages"]:
    print(f"  {s['name']:9s} {s['kind']:9s} {s['tokens']/1e9:7.3f}B tok  seq {s['seq']}  teacher={s.get('teacher')}  mix={s['mix']}")
''', hidden=False)

md("## 2 · Source files (written to the Colab VM; the same files are tested locally in `hsnlm/deepa1b/`)")
embed("deepa1b.py")
embed("deepa_mm.py")
embed("deepa_data.py")
embed("test_deepa1b.py")

md("## 3 · Correctness tests (~3–5 min; tiny random models). Do not skip these on a new GPU or library version.")
code(r"""
if RUN_TESTS and not HAS_CKPT:   # once per run: a resumed run already passed them (saves units every session)
    !python test_deepa1b.py cuda 2>&1 | grep -E "PASS|skip|FAIL|Error|assert|ALL|Traceback"
""")

md(r"""
## 4 · Start the data producers (background processes, resumable)
They stream and tokenize while you train, staying ≤6 shards ahead and deleting consumed shards. Re-running this cell is safe:
it does nothing if they are already running, and restarts them from their saved position if the VM was replaced.
Logs: `<run dir>/data/<mix>/producer.log`.
""")
code(r"""
import subprocess, sys, time, os, json
PRODUCERS = globals().setdefault("PRODUCERS", {})   # survives re-running this cell in the same kernel
def producer_alive(name):
    p = PRODUCERS.get(name)
    return p is not None and p.poll() is None        # poll() also reaps a dead (zombie) process
def start_producer(name, mix, shard_mtok):
    out = f"{R['data_root']}/{name}"; os.makedirs(out, exist_ok=True)
    if producer_alive(name): print(f"producer '{name}' already running"); return
    json.dump(mix, open(f"{out}/mix.json", "w"), indent=1)
    p = subprocess.Popen([sys.executable, "deepa_data.py", "--out", out, "--tokenizer", TOKENIZER, "--mix", f"{out}/mix.json",
                          "--shard_mtok", str(shard_mtok), "--ahead", "6"] + (["--keep"] if KEEP_SHARDS else []),
                         stdout=open(f"{out}/producer.log", "a"), stderr=subprocess.STDOUT, start_new_session=True,
                         env={**os.environ, "TOKENIZERS_PARALLELISM": "true"})
    PRODUCERS[name] = p; print(f"started producer '{name}' (pid {p.pid})")

for name in text_mixes_used:
    start_producer(name, TEXT_MIXES[name], P["shard_mtok"])
def log_tail(d, n=1):
    try: return open(f"{d}/producer.log").read().strip().splitlines()[-n:]
    except FileNotFoundError: return ["starting..."]
for name in text_mixes_used:   # wait until each text mix has val.bin + first shard (media stream on the fly)
    d = f"{R['data_root']}/{name}"
    def ready():
        if not os.path.exists(f"{d}/val.bin"): return False
        try: return json.load(open(f"{d}/state.json"))["next_shard"] > 0
        except Exception: return False
    while not ready():
        if not producer_alive(name):
            raise RuntimeError(f"producer '{name}' died; last log lines:\n" + "\n".join(log_tail(d, 15)))
        time.sleep(15); print(f"[{name}]", log_tail(d)[-1][-150:])
    print(f"[{name}] ready:", log_tail(d)[-1][-150:])
""")

md(r"""
### 4b · (optional) data-driven attention placement
With `PATTERN="longrange"`, this keeps full attention in the layers where the pretrained model actually attends furthest back
(the mass on keys >128 tokens away), at the DEEPA 1:4 share. It is computed once per run and saved.
""")
code(r"""
import sys, importlib; sys.path.insert(0, "."); import deepa1b as D; importlib.reload(D)
if R["init"] == "convert" and R["pattern"] == "longrange" and not D.CkptManager(R["local_dir"], R["drive_dir"]).latest():
    full = D.build_from_hf(R["hf_init"], dtype=torch.bfloat16, grad_ckpt=False).cuda().eval()
    x = D.val_batches(f"{R['data_root']}/main", 1024, 4, 1, "cuda")[0][:, :1024]
    pat, scores = D.longrange_pattern(full, x, n_attn=max(1, full.c.n_layers // 4))
    del full; torch.cuda.empty_cache()
    print("long-range attention mass per layer:", [round(s, 3) for s in scores]); print("pattern:", pat)
    R["pattern"] = pat; json.dump(R, open(f"{RUN_DIR}/run_config.json", "w"), indent=1)
else:
    print("pattern:", R["pattern"])
""")

md(r"""
## 5 · (optional) Throughput probe → real ETA per stage, run sized to `PLANNED_UNITS`
It runs ~12 steps of every stage on your GPU (nothing is saved; costs ~15–25 min) and turns the measured tokens/s into
hours. **With `UNITS_PER_HOUR` set, it then shrinks every stage proportionally so the whole run fits `PLANNED_UNITS`**
(minus `BUDGET_RESERVE`), never below each stage's `min_tokens`, and saves the fitted recipe and the measured speeds with the
run. It runs once per run. On a resumed run, changing `PLANNED_UNITS` re-sizes only the stages that have not started yet,
using the saved speeds (no new probe).
""")
code(r"""
import gc, importlib; importlib.reload(D)
FIT = R.get("budget_fitted") or {}
BASE_TOKENS = FIT.get("base_tokens") or [st["tokens"] for st in R["stages"]]   # the recipe before any fitting

def fit_budget(rate, first):
    # keep stages < first as they are; scale stages >= first by one factor so the run fits PLANNED_UNITS
    avail = PLANNED_UNITS / UNITS_PER_HOUR * (1 - BUDGET_RESERVE)
    hrs = lambda st, tok: tok / rate[st["name"]] / 3600
    fixed = sum(hrs(st, st["tokens"]) for st in R["stages"][:first])
    later = list(zip(R["stages"][first:], BASE_TOKENS[first:]))
    at = lambda f: fixed + sum(hrs(st, max(st.get("min_tokens", 0), b * f)) for st, b in later)
    lo, hi = 0.0, 1.0
    if at(1.0) <= avail: lo = 1.0
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            if at(mid) <= avail: lo = mid
            else: hi = mid
    for st, b in later: st["tokens"] = float(max(st.get("min_tokens", 0), b * lo))
    R["budget_fitted"] = {"factor": lo, "hours": at(lo), "units": PLANNED_UNITS, "units_per_hour": UNITS_PER_HOUR,
                          "base_tokens": BASE_TOKENS, "rates": rate}
    json.dump(R, open(f"{RUN_DIR}/run_config.json", "w"), indent=1)
    print(f"\nBUDGET: {avail:.1f} GPU-hours for the whole run ({PLANNED_UNITS} units) -> "
          + ("the full recipe fits" if lo == 1.0 else f"stages {first}+ scaled by {lo:.3f} (floors kept)") + f" = {at(lo):.1f} h")
    for i, st in enumerate(R["stages"]):
        print(f"  {st['name']:9s} {st['tokens']/1e9:7.3f}B tok  ≈ {hrs(st, st['tokens']):5.1f} h" + ("  (kept)" if i < first else ""))
    if at(lo) > avail: print("WARNING: even the per-stage minimums exceed the budget: use qwen35-0.8b or set MULTIMODAL=False")

def current_position():   # (stage index, step) of the newest checkpoint, local or Drive
    keys = []
    for d in (RUN_DIR, R["local_dir"]):
        try: keys.append(tuple(json.load(open(f"{d}/LATEST.json"))["key"]))
        except Exception: pass
    return max(keys) if keys else (0, 0)

if RUN_PROBE and not HAS_CKPT and not FIT.get("rates"):   # once per run; the speeds are saved with the fitted recipe
    for st, b in zip(R["stages"], BASE_TOKENS): st["tokens"] = b      # measure against the unfitted recipe
    rows = []
    for i, st in enumerate(R["stages"]):
        t = D.Trainer(R); t.run(probe_steps=12, probe_stage=i); rec = t.last_rec
        rows.append((st["name"], rec["tok_s"], rec["mem_gb"], st["tokens"] / rec["tok_s"] / 3600))
        del t; gc.collect(); torch.cuda.empty_cache()
    print(f"\n{'stage':10s} {'tok/s':>9s} {'peak GB':>8s} {'hours':>7s}")
    for n, ts, mg, h in rows: print(f"{n:10s} {ts:9.0f} {mg:8.1f} {h:7.1f}")
    need = sum(r[3] for r in rows)
    print(f"full recipe ≈ {need:.1f} h on {torch.cuda.get_device_name(0)} ({need/24:.1f} days)  (first stage may read low: compile time)")
    if max(r[2] for r in rows) > 0.92 * MEM: print("WARNING: peak memory is close to the GPU's limit; a longer run may run out of memory")
    if UNITS_PER_HOUR: fit_budget({n: ts for n, ts, _, _ in rows}, first=0)
elif FIT.get("rates") and UNITS_PER_HOUR and FIT.get("units") != PLANNED_UNITS:
    si, step = current_position()
    print(f"PLANNED_UNITS changed {FIT.get('units')} -> {PLANNED_UNITS}: re-sizing stages not started yet")
    fit_budget(FIT["rates"], first=si if step == 0 else si + 1)
elif FIT:
    print(f"run sized for {FIT['units']} units ≈ {FIT['hours']:.1f} GPU-hours (factor {FIT['factor']:.3f}); change PLANNED_UNITS to re-size")
""")

md(r"""
## 6 · Train (resumes automatically, stops before this session's units run out)
Re-run this cell, or *Run all*, after any disconnect. It finds the newest complete checkpoint (local or Drive) and continues
at the exact step. With `UNITS_PER_HOUR` set it trains until `COLAB_UNITS` (minus `BUDGET_RESERVE`, and minus the time
already used this session) is spent, then saves a checkpoint, waits until it is on Drive and exports `model_snapshot.pt`.
With `DISCONNECT_WHEN_PAUSED` it then flushes Drive and releases the GPU, so an unattended session stops spending units.
`SESSION_MINUTES>0` adds a tighter cap. Interrupting the cell (■) also saves a checkpoint first.
""")
code(r"""
#@title Train
DISCONNECT_WHEN_PAUSED = True  #@param {type:"boolean"}
import importlib, time, sys, glob; importlib.reload(D)
have_model = lambda: bool(D.CkptManager(R["local_dir"], R["drive_dir"]).latest() or glob.glob(f"{RUN_DIR}/model_after_*.pt"))
cap = SESSION_MINUTES or None
if UNITS_PER_HOUR and COLAB_UNITS:
    left = COLAB_UNITS / UNITS_PER_HOUR * 60 * (1 - BUDGET_RESERVE) - (time.time() - T_SESSION) / 60
    cap = left if cap is None else min(cap, left)
    print(f"this session: up to {max(left, 0) / 60:.1f} h of training, then save to Drive and stop "
          f"(~{COLAB_UNITS * BUDGET_RESERVE:.0f} units kept in reserve)")
if cap is not None and cap < 10:
    print("fewer than 10 minutes of units left in this session: not starting. Nothing is lost; resume with more units.")
else:
    trainer = D.Trainer(R)
    model = trainer.run(stop_after_minutes=cap)
    if trainer.finished:
        print("ALL STAGES DONE. Final model:", f"{RUN_DIR}/model_after_{R['stages'][-1]['name']}.pt")
    else:
        si, step = current_position()
        print(f"PAUSED at stage {si} ('{R['stages'][si]['name']}'), step {step}. Checkpoint and model_snapshot.pt are on Drive: {RUN_DIR}\n"
              f"To continue (e.g. next month): open this notebook, keep PRESET='{PRESET}' and RUN_NAME='{RUN_NAME}', "
              "set COLAB_UNITS to your new balance, Runtime -> Run all.")
        if DISCONNECT_WHEN_PAUSED and "google.colab" in sys.modules:
            for name in list(PRODUCERS): PRODUCERS[name].terminate()   # producers resume from their saved position
            from google.colab import runtime
            print("flushing Drive and releasing the GPU..."); flush_drive(); runtime.unassign()
""")

md("## 7 · Training curves")
code(guarded(r"""
import json, matplotlib.pyplot as plt
recs = [json.loads(l) for l in open(f"{RUN_DIR}/metrics.jsonl")]
keys = [("at", "attention-transfer MSE"), ("ce", "train CE (AR)"), ("ce_bd", "train CE (diffusion)"),
        ("val_ce", "val CE (AR)"), ("val_ce_bd@t.5", "val CE (diffusion, 50% masked)"), ("tok_s", "tokens/s")]
fig, axs = plt.subplots(2, 3, figsize=(16, 7)); axs = axs.ravel()
for ax, (k, title) in zip(axs, keys):
    for stg in dict.fromkeys(r["stage"] for r in recs):
        pts = [(r["tokens"] / 1e9, r[k]) for r in recs if r["stage"] == stg and k in r]
        if pts: ax.plot(*zip(*pts), label=stg, marker="." if len(pts) < 30 else None)
    ax.set_title(title); ax.set_xlabel("tokens (B)"); ax.grid(alpha=.3)
axs[0].legend(); plt.tight_layout(); plt.show()
"""))

md(r"""
## 8 · Generation: AR vs block diffusion vs self-speculative
`tokens/pass` is the hardware-independent speedup (AR = 1.0). This reference decoder recomputes the prefix every pass; a
cached engine (delta state + attention KV) turns the same passes/token into wall-clock gains. Speculative output must equal
greedy AR; it is checked below. The speculative mode drafts a whole block in **one** diffusion pass and verifies it in one AR
pass, so it beats AR as soon as more than 1 of 16 drafted tokens is accepted on average. An untrained model accepts ~1, so it reads < 1.0 until stage 3 has run.
""")
code(guarded(r"""
import importlib, glob, os; importlib.reload(D)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(TOKENIZER)
path = D.CkptManager(R["local_dir"], R["drive_dir"]).latest() or sorted(glob.glob(f"{RUN_DIR}/model_after_*.pt"), key=os.path.getmtime)[-1]
print("loading", path); gm = D.load_model(path)
import deepa_mm as M
prompts = ["The three laws of thermodynamics are", "def fibonacci(n):\n", "Question: A train travels 120 km in 1.5 hours. What is its average speed?\nAnswer:"]
for p in prompts:
    ids = torch.tensor([tok(p)["input_ids"]], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a, sa = D.generate_ar(gm, ids, 64, eos=tok.eos_token_id)
        b, sb = D.generate_blocks(gm, ids, 64, bs=16, steps=4, conf=0.9, verify=False, eos=tok.eos_token_id)
        c, sc = D.generate_blocks(gm, ids, 64, bs=16, steps=1, verify=True, eos=tok.eos_token_id)   # 1 draft pass + 1 verify pass per block
    print("=" * 100, "\nPROMPT:", p)
    print(f"--- AR ({sa['tokens']} tok, {sa['passes']} passes)\n", tok.decode(a[0, ids.shape[1]:]))
    print(f"--- block diffusion only ({sb['tokens_per_pass']:.2f} tok/pass)\n", tok.decode(b[0, ids.shape[1]:]))
    n = min(a.shape[1], c.shape[1])
    print(f"--- diffusion draft + AR verify: {sc['tokens_per_pass']:.2f} tok/pass, mean accepted {sc['mean_accepted']:.1f}/16, "
          f"identical to AR: {bool(torch.equal(a[:, :n], c[:, :n]))}")

if gm.mm is not None:   # one shared encoder, two modalities
    from datasets import load_dataset, Audio
    img_ex = next(iter(load_dataset("jxie/coco_captions", split="validation", streaming=True)))
    aud_ds = load_dataset("openslr/librispeech_asr", "clean", split="validation", streaming=True).cast_column("audio", Audio(decode=False))
    aud_ex = next(iter(aud_ds))
    demos = [("Describe this image briefly.", [(M.IMAGE, M.image_tensor(img_ex["image"], gm.c.mm["image_size"]))], img_ex["caption"]),
             ("Transcribe the audio.", [(M.AUDIO, M.log_mel(M.audio_wave(aud_ex["audio"]), gm.c.mm)[0])], aud_ex["text"])]
    for text, media, ref in demos:
        ids, md_ = M.chat_prompt(tok, gm.c.mm, text, media); ids = ids.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            Fp = M.media_features(gm.mm, md_, 1, ids.shape[1], "cuda", torch.bfloat16)
            out, st = D.generate_blocks(gm, ids, 48, bs=16, steps=1, verify=True, eos=gm.c.mm["tok"]["im_end"], mm_pos=Fp)
        print("=" * 100, f"\n{text}\n  model: {tok.decode(out[0, ids.shape[1]:]).split('<|im_end|>')[0]!r}\n  reference: {ref!r}"
              f"\n  ({st['tokens_per_pass']:.2f} tok/pass)")
"""))

md(r"""
## 9 · Benchmarks: your model vs the original vs a 14B reference (same harness, same settings)
Uses EleutherAI's `lm-evaluation-harness`. `EVAL_LIMIT` caps examples per task for speed (set `None` for full, publishable
numbers). A 14B reference needs ~30 GB in bf16 (H100/A100-80GB). Results are saved to Drive.
""")
code(guarded(r"""
#@title Evaluation
EVAL_TASKS = {"arc_easy": 0, "arc_challenge": 25, "hellaswag": 10, "piqa": 0, "winogrande": 5, "mmlu": 5}  # task: few-shot
EVAL_LIMIT = 300  #@param {type:"raw"}
COMPARE_ORIGINAL = True  #@param {type:"boolean"}
REFERENCE_14B = "Qwen/Qwen3-14B-Base"  #@param {type:"string"}
# the original Qwen3.5 is scored through the SAME adapter as the student (exact reference implementation in deepa1b.py)
import lm_eval, json, gc, time, importlib; importlib.reload(D)
def run_tasks(model_obj=None, hf_name=None):
    out = {}
    for task, k in EVAL_TASKS.items():
        kw = dict(tasks=[task], num_fewshot=k, limit=EVAL_LIMIT)
        r = (lm_eval.simple_evaluate(model=model_obj, **kw) if model_obj is not None else
             lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={hf_name},tokenizer={hf_name},dtype=bfloat16", batch_size=8, **kw))
        res = r["results"][task]; m = res.get("acc_norm,none", res.get("acc,none"))
        out[task] = m; print(f"  {task:15s} {m:.4f}")
    return out
table = {}
print("DEEPA student:"); table["deepa"] = run_tasks(model_obj=D.lm_eval_wrapper(gm, tok))
del gm; gc.collect(); torch.cuda.empty_cache()
if COMPARE_ORIGINAL and R["hf_init"]:
    print(R["hf_init"])
    if R["init"] == "qwen35":
        ref = D.build_reference(R["hf_init"]).cuda().eval()
        table[R["hf_init"]] = run_tasks(model_obj=D.lm_eval_wrapper(ref, tok)); del ref; gc.collect(); torch.cuda.empty_cache()
    else:
        table[R["hf_init"]] = run_tasks(hf_name=R["hf_init"])
if REFERENCE_14B:
    print(REFERENCE_14B); table[REFERENCE_14B] = run_tasks(hf_name=REFERENCE_14B)
json.dump({"limit": EVAL_LIMIT, "fewshot": EVAL_TASKS, "results": table}, open(f"{RUN_DIR}/eval_{int(time.time())}.json", "w"), indent=1)
names = list(table); print("\n" + "task".ljust(16) + "".join(n.split("/")[-1][:22].rjust(24) for n in names))
for t in EVAL_TASKS: print(t.ljust(16) + "".join(f"{table[n][t]:24.4f}" for n in names))
""", keep=5))

md(r"""
## 10 · What to try next (each with a kill criterion, in the style of `RESEARCH_V2.md` §7)

| # | Question | How | Pass | If it fails |
|---|---|---|---|---|
| N0 | Does DEEPA add anything on top of a strong hybrid? | eval + long-context + parity/state-tracking probes: DEEPA student vs the original Qwen3.5 at equal size | DEEPA ≥ Qwen3.5 on extrapolation / state tracking, ≤2 points behind elsewhere | the DEEPA-specific parts (β∈[0,2], dyadic mixer, ALiBi) are not paying at this scale: report it |
| N1 | How much did conversion cost? | eval cell: student vs `hf_init` after `kd` | within ~2 points avg | more `transfer`/`kd` tokens; check the calibration log line (nMSE after should be ≲0.3) |
| N2 | Is block diffusion learning? | `val_ce_bd@t.5` vs `val_ce` | gap shrinking through `unified` | raise `bd_w`; lower `t_hi`; block 8 |
| N3 | Real speculative gain | gen cell `tokens/pass` with verify (1 draft pass + 1 verify pass per block) | ≥2 tok/pass on prose/code | more `unified` tokens; block 8; fold the draft into the verify pass (TiDAR-style) |
| N4 | Does the bigger teacher pay? | anneal with Qwen3.5-9B vs the run's own base as teacher on GSM8K/MATH (add `gsm8k` to `EVAL_TASKS`) | clear domain gain | keep the smaller teacher (cheaper) |
| N7 | `BASE=post-trained` vs `base` | same budget, both variants, eval + chat samples | post-trained keeps instruction following after conversion | use `base` + more SFT data in the anneal mix |
| N5 | Long context: DEEPA's main strength | continue `unified` at `seq=8192` for 0.3B tokens | ruler/needle tasks hold up to 4× the trained length | — |
| N6 | Scratch vs convert at equal tokens | `scratch-1b` preset on a matched budget | — (a research baseline, expected to lose on benchmarks) | — |

**Not yet built:** a cached decode engine (delta state + attention KV + per-block state commit). The math is in place
(`DeepaMixer` already separates read-only noisy tokens), but wall-clock serving numbers need that engine.
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "H100", "provenance": [], "machine_shape": "hm"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:  # nbformat wants a list of lines
    src = c["source"]; c["source"] = [l + "\n" for l in src.split("\n")[:-1]] + [src.split("\n")[-1]]
out = os.path.join(HERE, "DEEPA_1B_Colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, f"({len(cells)} cells)")
