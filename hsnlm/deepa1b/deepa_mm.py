"""Shared multimodal encoder for DEEPA-1B: ONE pretrained ViT trunk for images AND audio.

Two encoders, same interface (encode([(modality, tensor), ...]) -> list of [n_tokens, lm_dim]):
  kind "qwen35"  Qwen3.5's own vision tower (the default with a Qwen3.5 base: already aligned with the LM). A still image is
                 fed as Qwen does (2 identical frames); an audio log-mel spectrogram is fed as a 1-channel picture through the
                 SAME patch conv, positions (the tower interpolates its learned grid to any aspect ratio) and trunk, plus a
                 learned audio-modality vector (zero-init) after the patch conv.
  kind "siglip"  SigLIP2 trunk with per-modality stems (below), for the Qwen3 path.

  image  [3,224,224] --(pretrained patch conv)--\
                                                 + modality emb + pos --> shared SigLIP trunk --> 2x2 merge --> shared MLP --> LM tokens
  audio  log-mel [1,128,F] --(1-ch patch conv)--/

Why one trunk: an image-pretrained ViT transfers to spectrograms when the patch conv is initialised by summing its RGB
weights and the position embeddings are interpolated to the spectrogram grid (Audio Spectrogram Transformer). Sharing
the trunk and the projector puts both modalities in the same space, keeps the parameter count small (~93M for base)
and means every modality trains the same weights.

Media enter the LM as placeholder tokens (<|image_pad|> / audio pad) whose embeddings are replaced by encoder outputs.
They are always CLEAN context in the unified layout: never masked, never a prediction target.

Data: MMStream streams Hugging Face datasets (or a synthetic offline source), builds ChatML samples with loss only
on assistant tokens, mixes sources deterministically by sample counts, and resumes EXACTLY: every queued sample
carries the dataset state right after it, and the trainer saves the state of the last sample it consumed.
"""
import io, os, json, math, threading, queue, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# special tokens per tokenizer family (the config carries them, so one code path serves both)
QWEN3_TOK = dict(img_start=151652, img_end=151653, img_pad=151655,   # <|vision_start|> <|vision_end|> <|image_pad|>
                 aud_start=151670, aud_end=151671, aud_pad=151672,   # free embedding rows (151669 is [MASK])
                 im_start=151644, im_end=151645, eos=151643)         # <|im_start|> <|im_end|> <|endoftext|>
QWEN35_TOK = dict(img_start=248053, img_end=248054, img_pad=248056,  # Qwen3.5 has real audio tokens too:
                  aud_start=248070, aud_end=248071, aud_pad=248076,  # <|audio_start|> <|audio_end|> <|audio_pad|>
                  im_start=248045, im_end=248046, eos=248044)
IMG_START, IMG_END, IMG_PAD = QWEN3_TOK["img_start"], QWEN3_TOK["img_end"], QWEN3_TOK["img_pad"]   # Qwen3 defaults (back-compat)
AUD_START, AUD_END, AUD_PAD = QWEN3_TOK["aud_start"], QWEN3_TOK["aud_end"], QWEN3_TOK["aud_pad"]
IM_START, IM_END, EOS = QWEN3_TOK["im_start"], QWEN3_TOK["im_end"], QWEN3_TOK["eos"]
IMAGE, AUDIO = 0, 1

def _hub_file(name, fn):
    if os.path.isdir(name): return os.path.join(name, fn)
    from huggingface_hub import hf_hub_download
    return hf_hub_download(name, fn)

def hub_config(name):
    return json.load(open(_hub_file(name, "config.json")))

def load_safetensors(name, prefixes):
    """All tensors of a (local or Hub) checkpoint whose names start with one of `prefixes`, without building the HF model."""
    from safetensors.torch import load_file
    try: files = sorted(set(json.load(open(_hub_file(name, "model.safetensors.index.json")))["weight_map"].values()))
    except Exception: files = ["model.safetensors"]
    out = {}
    for f in files:
        for k, v in load_file(_hub_file(name, f)).items():
            if k.startswith(tuple(prefixes)): out[k] = v
    return out

def mm_config(encoder="google/siglip2-base-patch16-224", audio_seconds=20.48, n_mels=128, merge=2, from_hf=True, **over):
    """kind is detected from the encoder checkpoint: a Qwen3.5 model -> its vision tower; anything else -> SigLIP trunk.
    Tests pass from_hf=False with kind/vision/... given explicitly."""
    c = dict(kind="siglip", tok=dict(QWEN3_TOK), assistant_prefix="", encoder=encoder, image_size=224, patch=16, width=768,
             layers=12, heads=12, mlp=3072, eps=1e-6, n_mels=n_mels, merge=merge, audio_seconds=audio_seconds)
    if from_hf and encoder:
        hc = hub_config(encoder)
        if str(hc.get("model_type", "")).startswith("qwen3_5"):
            vc = hc["vision_config"]
            c.update(kind="qwen35", tok=dict(QWEN35_TOK), vision=vc, patch=vc["patch_size"], merge=vc["spatial_merge_size"],
                     width=vc["hidden_size"], image_size=384,                       # 384 px -> 12x12 = 144 tokens per image
                     assistant_prefix="<think>\n\n</think>\n\n")                 # Qwen3.5 non-thinking reply format
        else:
            from transformers import AutoConfig
            hc = AutoConfig.from_pretrained(encoder); hc = getattr(hc, "vision_config", hc)
            c.update(image_size=hc.image_size, patch=hc.patch_size, width=hc.hidden_size, layers=hc.num_hidden_layers,
                     heads=hc.num_attention_heads, mlp=hc.intermediate_size, eps=hc.layer_norm_eps)
    c.update(over)
    if c["kind"] == "qwen35" and "tok" not in over: c["tok"] = dict(QWEN35_TOK)
    q = c["patch"] * c["merge"]
    c["frames"] = int(c["audio_seconds"] * 100) // q * q          # 10 ms hop; grid must be divisible by patch*merge
    assert c["n_mels"] % q == 0 and (c["image_size"] // c["patch"]) % c["merge"] == 0
    return c

def n_tokens(c, modality):
    g = (c["image_size"] // c["patch"]) ** 2 if modality == IMAGE else (c["n_mels"] // c["patch"]) * (c["frames"] // c["patch"])
    return g // c["merge"] ** 2

# ----------------------------------------------------------------------------------------------------------------
# encoder
# ----------------------------------------------------------------------------------------------------------------
class VBlock(nn.Module):  # SigLIP encoder layer (pre-LN, biased projections, tanh-GELU)
    def __init__(s, c):
        super().__init__(); w = c["width"]; s.h = c["heads"]
        s.ln1 = nn.LayerNorm(w, eps=c["eps"]); s.ln2 = nn.LayerNorm(w, eps=c["eps"])
        s.q, s.k, s.v, s.o = (nn.Linear(w, w) for _ in range(4))
        s.fc1 = nn.Linear(w, c["mlp"]); s.fc2 = nn.Linear(c["mlp"], w)
    def forward(s, x):
        B, N, W = x.shape; y = s.ln1(x)
        q, k, v = (t(y).view(B, N, s.h, W // s.h).transpose(1, 2) for t in (s.q, s.k, s.v))
        x = x + s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, W))
        return x + s.fc2(F.gelu(s.fc1(s.ln2(x)), approximate="tanh"))

class SharedMMEncoder(nn.Module):
    def __init__(s, c, lm_dim):
        super().__init__(); s.c = c; w, p, m = c["width"], c["patch"], c["merge"]
        s.gi = (c["image_size"] // p, c["image_size"] // p); s.ga = (c["n_mels"] // p, c["frames"] // p)
        s.img_stem = nn.Conv2d(3, w, p, p); s.img_pos = nn.Parameter(torch.zeros(s.gi[0] * s.gi[1], w))
        s.aud_stem = nn.Conv2d(1, w, p, p); s.aud_pos = nn.Parameter(torch.zeros(s.ga[0] * s.ga[1], w))
        s.mod = nn.Parameter(torch.zeros(2, w))
        s.blocks = nn.ModuleList([VBlock(c) for _ in range(c["layers"])]); s.post = nn.LayerNorm(w, eps=c["eps"])
        s.merger = nn.Sequential(nn.LayerNorm(w * m * m), nn.Linear(w * m * m, lm_dim), nn.GELU(), nn.Linear(lm_dim, lm_dim))
        s.grad_ckpt = True; s.out_dim = lm_dim

    def encode(s, items):  # [(modality, tensor)] -> list of [n_tokens, lm_dim], in input order
        out = [None] * len(items)
        for mod, fn in ((IMAGE, s.encode_images), (AUDIO, s.encode_audio)):
            idx = [i for i, (m, _) in enumerate(items) if m == mod]
            if not idx: continue
            feats = fn(torch.stack([items[i][1] for i in idx]))
            for i, f in zip(idx, feats): out[i] = f
        return out

    def trunk(s, x):
        for b in s.blocks:
            x = checkpoint(b, x, use_reentrant=False) if (s.training and s.grad_ckpt and torch.is_grad_enabled()) else b(x)
        return s.post(x)

    def _merge(s, x, grid):
        B, _, W = x.shape; m = s.c["merge"]; H, Wd = grid
        x = x.view(B, H // m, m, Wd // m, m, W).permute(0, 1, 3, 2, 4, 5).reshape(B, (H // m) * (Wd // m), m * m * W)
        return s.merger(x)

    def image_features(s, px):   # [B,3,H,W] in [-1,1] -> trunk output (pre-merge), for tests
        return s.trunk(s.img_stem(px).flatten(2).transpose(1, 2) + s.img_pos + s.mod[IMAGE])

    def encode_images(s, px): return s._merge(s.image_features(px), s.gi)

    def encode_audio(s, mel):    # [B,1,n_mels,frames]
        x = s.aud_stem(mel).flatten(2).transpose(1, 2) + s.aud_pos + s.mod[AUDIO]
        return s._merge(s.trunk(x), s.ga)

    @torch.no_grad()
    def load_siglip(s, name):
        """Pretrained SigLIP(2) vision tower -> image stem, positions, trunk. Audio stem = sum of RGB filters, audio
        positions = bicubic interpolation of the image grid (AST initialisation)."""
        from transformers import SiglipVisionModel
        sd = SiglipVisionModel.from_pretrained(name, torch_dtype=torch.float32).state_dict()
        sd = {k[len("vision_model."):] if k.startswith("vision_model.") else k: v for k, v in sd.items()}  # prefix differs across transformers versions
        g = lambda k: sd[k]
        s.img_stem.weight.copy_(g("embeddings.patch_embedding.weight")); s.img_stem.bias.copy_(g("embeddings.patch_embedding.bias"))
        s.img_pos.copy_(g("embeddings.position_embedding.weight"))
        for i, b in enumerate(s.blocks):
            p = f"encoder.layers.{i}."
            for mine, theirs in (("ln1", "layer_norm1"), ("ln2", "layer_norm2"), ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"),
                                 ("v", "self_attn.v_proj"), ("o", "self_attn.out_proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
                getattr(b, mine).weight.copy_(g(p + theirs + ".weight")); getattr(b, mine).bias.copy_(g(p + theirs + ".bias"))
        s.post.weight.copy_(g("post_layernorm.weight")); s.post.bias.copy_(g("post_layernorm.bias"))
        s.aud_stem.weight.copy_(s.img_stem.weight.sum(1, keepdim=True)); s.aud_stem.bias.copy_(s.img_stem.bias)
        grid = s.img_pos.T.reshape(1, -1, *s.gi)
        s.aud_pos.copy_(F.interpolate(grid, size=s.ga, mode="bicubic", align_corners=False).reshape(-1, s.ga[0] * s.ga[1]).T)
        s.mod.zero_()

class QwenVisionEncoder(nn.Module):
    """Qwen3.5's vision tower (HF module, so it matches Qwen exactly) shared by images and audio spectrograms."""
    def __init__(s, c, lm_dim):
        super().__init__(); s.c = c
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
        vc = Qwen3_5VisionConfig(**{k: v for k, v in c["vision"].items() if k not in ("architectures", "transformers_version")})
        vc._attn_implementation = "sdpa"
        assert vc.out_hidden_size == lm_dim, (vc.out_hidden_size, lm_dim)
        s.vis = Qwen3_5VisionModel(vc)
        s.vis.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})  # only active in train()
        s.aud_mod = nn.Parameter(torch.zeros(vc.hidden_size))      # audio-modality vector, added after the shared patch conv
        s.P, s.Tp, s.m, s.out_dim = vc.patch_size, vc.temporal_patch_size, vc.spatial_merge_size, lm_dim
        s._add = None
        s.vis.patch_embed.register_forward_hook(lambda mod, inp, out: out if s._add is None else out + s._add.to(out.dtype))

    def patchify(s, x):
        """[3,H,W] image in [-1,1] or [1,H,W] spectrogram -> Qwen pixel_values [n, 3*Tp*P*P] and grid (1, H/P, W/P).
        Same layout as Qwen2VLImageProcessor: a still image is Tp identical frames; patches ordered by 2x2 merge window."""
        x = x.float()
        if x.shape[0] == 1: x = x.expand(3, -1, -1)
        C, H, W = x.shape; P, Tp, m = s.P, s.Tp, s.m; gh, gw = H // P, W // P
        p = x[None].expand(Tp, C, H, W).reshape(1, Tp, C, gh // m, m, P, gw // m, m, P).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return p.reshape(gh * gw, C * Tp * P * P), (1, gh, gw)

    def encode(s, items):
        dev = s.aud_mod.device; pv, grids, add = [], [], []
        for mod, x in items:
            p, g = s.patchify(x.to(dev)); pv.append(p); grids.append(g)
            add.append(s.aud_mod.expand(p.shape[0], -1) if mod == AUDIO else s.aud_mod.new_zeros(p.shape[0], s.aud_mod.numel()))
        s._add = torch.cat(add)
        try:
            out = s.vis(torch.cat(pv), grid_thw=torch.tensor(grids, device=dev)).pooler_output
        finally:
            s._add = None
        return list(out.split([g[1] * g[2] // s.m ** 2 for g in grids]))

    @torch.no_grad()
    def load_pretrained(s, name):
        sd = load_safetensors(name, ["model.visual."])
        s.vis.load_state_dict({k[len("model.visual."):]: v for k, v in sd.items()}, strict=True)
        s.aud_mod.zero_()

def build_encoder(c, lm_dim, load=True):
    """The encoder for config c; with load=True the pretrained weights are loaded (else they come from a checkpoint)."""
    if c.get("kind") == "qwen35":
        e = QwenVisionEncoder(c, lm_dim)
        if load and c.get("encoder"): e.load_pretrained(c["encoder"])
        return e
    e = SharedMMEncoder(c, lm_dim)
    if load:
        with torch.no_grad():
            for m in e.merger:
                if isinstance(m, nn.Linear): nn.init.normal_(m.weight, std=0.02); nn.init.zeros_(m.bias)
        if c.get("encoder"): e.load_siglip(c["encoder"])
    return e

# ----------------------------------------------------------------------------------------------------------------
# preprocessing
# ----------------------------------------------------------------------------------------------------------------
_MEL = {}
def mel_filterbank(n_mels, n_fft=400, sr=16000):
    key = (n_mels, n_fft, sr)
    if key not in _MEL:
        hz2mel = lambda f: 2595 * np.log10(1 + f / 700); mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
        pts = mel2hz(np.linspace(hz2mel(0), hz2mel(sr / 2), n_mels + 2)); freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
        fb = np.zeros((n_mels, len(freqs)))
        for i in range(n_mels):
            lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
            fb[i] = np.clip(np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)), 0, None)
        _MEL[key] = torch.tensor(fb, dtype=torch.float32)
    return _MEL[key]

def log_mel(wav, c):
    """wav [S] or [B,S] float at 16 kHz -> [B,1,n_mels,frames], Whisper-style log10 + dynamic-range clamp, ~[-1,1]."""
    wav = wav[None] if wav.dim() == 1 else wav
    S = c["frames"] * 160
    wav = F.pad(wav[:, :S], (0, max(0, S - wav.shape[1])))
    spec = torch.stft(wav, 400, 160, window=torch.hann_window(400, device=wav.device), return_complex=True).abs() ** 2
    mel = mel_filterbank(c["n_mels"]).to(wav.device) @ spec[..., :c["frames"]]
    x = torch.log10(mel.clamp(min=1e-10)); x = torch.maximum(x, x.amax((1, 2), keepdim=True) - 8.0)
    return ((x + 4.0) / 4.0)[:, None]

def image_tensor(img, size):
    from PIL import Image
    if not isinstance(img, Image.Image): img = Image.open(io.BytesIO(img["bytes"]) if isinstance(img, dict) else img)
    img = img.convert("RGB").resize((size, size), Image.BICUBIC)
    return (torch.from_numpy(np.asarray(img, dtype=np.float32)).permute(2, 0, 1) / 255.0 - 0.5) / 0.5

def audio_wave(a, sr_out=16000):
    """Decode an undecoded HF Audio cell ({'bytes','path'}) or an {'array','sampling_rate'} dict -> 1-D float tensor."""
    if "array" in a and a["array"] is not None:
        x, sr = np.asarray(a["array"], dtype=np.float32), a["sampling_rate"]
    else:
        import soundfile as sf
        x, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
    x = torch.from_numpy(np.ascontiguousarray(x))
    if x.dim() == 2: x = x.mean(1)
    if sr != sr_out:
        try:
            import torchaudio; x = torchaudio.functional.resample(x, sr, sr_out)
        except Exception:
            x = F.interpolate(x[None, None], size=int(len(x) * sr_out / sr), mode="linear", align_corners=False)[0, 0]
    return x

# ----------------------------------------------------------------------------------------------------------------
# samples (ChatML; loss on assistant tokens only)
# ----------------------------------------------------------------------------------------------------------------
CAPTION_PROMPTS = ["Describe this image briefly.", "Write a short caption for this image.", "What does this image show?"]
SOUND_PROMPTS = ["Describe the sound.", "What can you hear in this audio?", "Write a short caption for this audio clip."]
ASR_PROMPTS = ["Transcribe the audio.", "Write down exactly what is said."]

def media_ids(c, media):
    t = c["tok"]; out = []
    for mod, _ in media:
        n = n_tokens(c, mod)
        out += [t["img_start"]] + [t["img_pad"]] * n + [t["img_end"]] if mod == IMAGE else [t["aud_start"]] + [t["aud_pad"]] * n + [t["aud_end"]]
    return out

def chat_sample(tok, c, turns, media, T):
    """turns: [(role, text)]; media go at the start of the first user turn. Returns ids, labels (1 = predict)."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; t = c["tok"]
    pre = enc(c["assistant_prefix"]) if c.get("assistant_prefix") else []
    ids, lab = [], []
    for i, (role, text) in enumerate(turns):
        head = [t["im_start"]] + enc(role + "\n") + (pre if role == "assistant" else [])   # prefix is context, not a target
        body = (media_ids(c, media) if i == 0 else []) + enc(text)
        tail = [t["im_end"]]; nl = enc("\n")
        ids += head + body + tail + nl
        lab += [0] * len(head) + ([1] * (len(body) + 1) if role == "assistant" else [0] * (len(body) + 1)) + [0] * len(nl)
    ids.append(t["eos"]); lab.append(0)
    if len(ids) > T + 1:
        n_media = sum(n_tokens(c, m) + 2 for m, _ in media)
        if n_media + 8 > T: return None
        ids, lab = ids[:T + 1], lab[:T + 1]
    if not any(lab): return None
    return ids, lab

def build_sample(spec, ex, tok, c, T, k):
    """k = per-source sample counter (deterministic prompt choice). Returns (ids, labels, media) or None."""
    f = spec["format"]
    if f == "synthetic":  # offline, learnable: solid-colour images / pure tones -> their names
        rng = np.random.default_rng(k)
        if rng.random() < 0.5:
            names = ["red", "green", "blue", "white", "black", "yellow"]; i = int(rng.integers(len(names)))
            rgb = {"red": (1, -1, -1), "green": (-1, 1, -1), "blue": (-1, -1, 1), "white": (1, 1, 1), "black": (-1, -1, -1), "yellow": (1, 1, -1)}[names[i]]
            px = torch.tensor(rgb, dtype=torch.float32)[:, None, None].expand(3, c["image_size"], c["image_size"]).clone()
            media, ans, prompt = [(IMAGE, px)], f"A {names[i]} square.", CAPTION_PROMPTS[k % 3]
        else:
            names = ["low", "middle", "high"]; i = int(rng.integers(3)); hz = (220, 880, 3520)[i]
            t = torch.arange(int(16000 * min(2.0, c["audio_seconds"]))) / 16000
            media, ans, prompt = [(AUDIO, log_mel(0.5 * torch.sin(2 * math.pi * hz * t), c)[0])], f"A {names[i]} tone.", SOUND_PROMPTS[k % 3]
        r = chat_sample(tok, c, [("user", prompt), ("assistant", ans)], media, T)
        return None if r is None else (*r, media)
    if f in ("caption", "audiocap", "asr"):
        col = spec["media_field"]; txt = ex[spec["text_field"]]
        txt = txt[k % len(txt)] if isinstance(txt, list) else txt
        if not txt: return None
        if f == "caption":
            media, prompt = [(IMAGE, image_tensor(ex[col], c["image_size"]))], CAPTION_PROMPTS[k % len(CAPTION_PROMPTS)]
        else:
            w = audio_wave(ex[col])
            if f == "asr":
                if len(w) > c["frames"] * 160: return None            # never cut speech away from its transcript
                txt = txt.strip().lower(); txt = txt[:1].upper() + txt[1:] + "."
            media = [(AUDIO, log_mel(w, c)[0])]
            prompt = (ASR_PROMPTS if f == "asr" else SOUND_PROMPTS)[k % 2]
        r = chat_sample(tok, c, [("user", prompt), ("assistant", txt.strip())], media, T)
    elif f == "cauldron":  # {'images': [...], 'texts': [{'user','assistant'}]}
        imgs = ex["images"]
        if not imgs or len(imgs) > spec.get("max_images", 2): return None
        media = [(IMAGE, image_tensor(im, c["image_size"])) for im in imgs]
        turns = []
        for t in ex["texts"]: turns += [("user", t["user"]), ("assistant", t["assistant"])]
        r = chat_sample(tok, c, turns, media, T)
    elif f == "llava":     # {'image', 'conversations': [{'from','value'}]}
        if ex.get("image") is None: return None
        media = [(IMAGE, image_tensor(ex["image"], c["image_size"]))]
        role = {"human": "user", "gpt": "assistant"}
        turns = [(role.get(t["from"], "user"), t["value"].replace("<image>", "").strip()) for t in ex["conversations"]]
        r = chat_sample(tok, c, turns, media, T)
    else:
        raise ValueError(f)
    return None if r is None else (*r, media)

# ----------------------------------------------------------------------------------------------------------------
# resumable multimodal stream
# ----------------------------------------------------------------------------------------------------------------
class MMSource:
    def __init__(s, spec, tok, c, T, state, qsize=64):
        s.spec, s.name = spec, spec["name"]; s.k = state["k"] if state else 0
        s.q = queue.Queue(qsize); s.err = None; s.stop = False
        s.ds = None
        if spec["format"] != "synthetic":
            from datasets import load_dataset, Audio
            ds = load_dataset(spec["path"], spec.get("config"), split=spec.get("split", "train"), streaming=True)
            if spec["format"] in ("asr", "audiocap"):
                ds = ds.cast_column(spec["media_field"], Audio(decode=False))  # decode ourselves (soundfile): no torchcodec needed
            if state and state.get("ds_state") is not None: ds.load_state_dict(state["ds_state"])
            elif state and s.k: ds = ds.skip(s.k)
            s.ds = ds
        s.th = threading.Thread(target=s._run, args=(tok, c, T), daemon=True); s.th.start()

    def _run(s, tok, c, T):
        try:
            k = s.k
            if s.ds is None:
                while not s.stop:
                    smp = build_sample(s.spec, None, tok, c, T, k); k += 1
                    if not s._put((smp, {"k": k})): return
                return
            while not s.stop:
                for ex in s.ds:
                    k += 1
                    try: smp = build_sample(s.spec, ex, tok, c, T, k)
                    except Exception: smp = None                     # undecodable media: skip, but keep position
                    if not s._put((smp, {"k": k, "ds_state": s.ds.state_dict()})): return
                # epoch boundary: iterate the stream again
        except Exception as e:
            s.err = e; s._put((None, None))

    def _put(s, item):
        """Blocking put that still notices close(): a thread stuck on a full queue would otherwise outlive the
        stream and crash the interpreter at exit (it would be inside HF/pyarrow code)."""
        while not s.stop:
            try: s.q.put(item, timeout=0.5); return True
            except queue.Full: pass
        return False

    def close(s):
        s.stop = True
        while s.th.is_alive():
            try:
                while True: s.q.get_nowait()
            except queue.Empty: pass
            s.th.join(timeout=0.5)

    def get(s):
        while True:
            smp, st = s.q.get()
            if st is None: raise RuntimeError(f"mm source {s.name} failed: {s.err!r}")
            s.state = st
            if smp is not None: return smp

class MMStream:
    """Yields (x [B,T+1], labels [B,T+1], media) batches. Mixing: next sample from the source furthest below its
    weight share (by sample count) -> deterministic, no RNG. state_dict() = per-source state of the LAST CONSUMED
    sample, so a restart continues exactly where training stopped."""
    def __init__(s, specs, tok, c, T, mb, state=None, device="cuda"):
        s.specs, s.c, s.T, s.mb, s.device = specs, c, T, mb, device
        st = state or {}
        s.src = [MMSource(sp, tok, c, T, st.get("sources", {}).get(sp["name"])) for sp in specs]
        s.w = np.array([sp["weight"] for sp in specs], dtype=np.float64); s.w /= s.w.sum()
        s.cnt = np.array([st.get("count", {}).get(sp["name"], 0) for sp in specs], dtype=np.float64)
        s.src_state = {sp["name"]: (st.get("sources", {}).get(sp["name"])) for sp in specs}

    def next(s):
        tk = s.c["tok"]
        ids = torch.full((s.mb, s.T + 1), tk["eos"], dtype=torch.long); lab = torch.zeros((s.mb, s.T + 1), dtype=torch.bool)
        media = []                                                   # (row, start, modality, tensor) in row-major order
        for r in range(s.mb):
            i = int(np.argmin(s.cnt - s.w * s.cnt.sum()))
            smp_ids, smp_lab, smp_media = s.src[i].get()
            s.cnt[i] += 1; s.src_state[s.specs[i]["name"]] = s.src[i].state
            n = len(smp_ids); ids[r, :n] = torch.tensor(smp_ids); lab[r, :n] = torch.tensor(smp_lab, dtype=torch.bool)
            t = torch.tensor(smp_ids); starts = torch.nonzero((t == tk["img_start"]) | (t == tk["aud_start"])).flatten().tolist()
            for (mod, x), st in zip(smp_media, starts):
                if st + 1 + n_tokens(s.c, mod) <= s.T + 1: media.append((r, st + 1, mod, x))
        return ids.to(s.device), lab.to(s.device), media

    def state_dict(s):
        return {"sources": dict(s.src_state), "count": {sp["name"]: float(c) for sp, c in zip(s.specs, s.cnt)}, "T": s.T}

    def close(s):
        for x in s.src: x.stop = True
        for x in s.src: x.close()

def media_features(enc, media, B, P, device, dtype):
    """Encode all media of a batch in one encoder call and scatter them into a per-POSITION feature tensor [B,P,D] that
    DeepaLM.hidden(..., mm_pos=...) reads at placeholder tokens."""
    Fp = torch.zeros(B, P, enc.out_dim, device=device, dtype=dtype)
    if not media: return Fp
    feats = enc.encode([(m, x.to(device)) for _, _, m, x in media])
    for (r, st, _, _), f in zip(media, feats):
        n_ok = min(f.shape[0], P - st)
        if n_ok > 0: Fp[r, st:st + n_ok] = f[:n_ok].to(dtype)
    return Fp

def chat_prompt(tok, c, text, media):
    """Inference prompt: user turn with media + text, then an open assistant turn. Returns ids [1,N] and the media
    list (row, start, modality, tensor) that media_features expects."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]; tk = c["tok"]
    ids = ([tk["im_start"]] + enc("user\n") + media_ids(c, media) + enc(text) + [tk["im_end"]] + enc("\n") + [tk["im_start"]]
           + enc("assistant\n") + (enc(c["assistant_prefix"]) if c.get("assistant_prefix") else []))
    t = torch.tensor(ids)
    starts = torch.nonzero((t == tk["img_start"]) | (t == tk["aud_start"])).flatten().tolist()
    return t[None], [(0, st + 1, m, x) for (m, x), st in zip(media, starts)]
