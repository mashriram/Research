"""Correctness tests for deepa1b.py. Run: python test_deepa1b.py [cpu|cuda]  (tiny random models, minutes)."""
import os, sys, json, shutil, tempfile, math
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepa1b as D

DEV = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
TMP = tempfile.mkdtemp(prefix="deepa1b_test_")
ok = lambda name: print(f"PASS  {name}", flush=True)

def tiny_hf():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    cfg = Qwen3Config(vocab_size=512, hidden_size=128, intermediate_size=256, num_hidden_layers=4, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=32, max_position_embeddings=4096, tie_word_embeddings=True,
                      rope_theta=10000.0)
    torch.manual_seed(0); m = Qwen3ForCausalLM(cfg).eval()
    path = os.path.join(TMP, "tiny_qwen3"); m.save_pretrained(path)
    return m, path

def test_hf_equivalence(hf, path):
    ours = D.build_from_hf(path, mask_id=500).eval()
    x = torch.randint(0, 500, (2, 64))
    with torch.no_grad():
        a = hf(x).logits; b = ours.logits(x)
    err = (a - b).abs().max().item(); assert err < 1e-4, err
    ok(f"HF Qwen3 weights load exactly (max |dlogit| = {err:.1e})")

def test_gdr():
    if not (D.HAVE_FLA and DEV == "cuda"): return print("skip  fla vs reference (no CUDA/fla)")
    torch.manual_seed(0); B, T, H, d = 2, 200, 4, 64
    q, k = [F.normalize(torch.randn(B, T, H, d, device="cuda"), dim=-1) for _ in range(2)]
    v = torch.randn(B, T, H, d, device="cuda")
    beta = 2 * torch.rand(B, T, H, device="cuda"); g = torch.log(0.8 + 0.2 * torch.rand(B, T, H, device="cuda"))
    keep = (torch.rand(T, device="cuda") > 0.3).float()[None, :, None]; beta, g = beta * keep, g * keep
    a = D.gdr(q, k, v, g, beta, d ** -0.5); b = D.gdr_ref(q, k, v, g, beta, d ** -0.5)
    err = (a - b).abs().max().item(); assert err < 2e-3, err
    ok(f"fla chunk kernel == exact reference incl. read-only (beta=0,g=0) tokens (max err {err:.1e})")

Q35_LAYOUT = dict(d_heads_qk=2, d_heads_v=4, d_head_dim=16, attn_gate=True, rotary_frac=0.25)   # Qwen3.5-style DEEPA

def tiny_model(pattern="ddad", posenc="rope", q35=False, **kw):
    torch.manual_seed(0)
    c = D.ModelCfg(vocab=512, dim=128, n_layers=len(pattern), n_heads=4, n_kv_heads=2, head_dim=32, mlp_hidden=256,
                   pattern=pattern, posenc=posenc, mask_id=511, grad_ckpt=False, **{**(Q35_LAYOUT if q35 else {}), **kw})
    m = D.DeepaLM(c).to(DEV).eval()
    with torch.no_grad():  # make the intra-block branch active so the test exercises it
        for b in m.blocks:
            if b.kind == "d": b.mix.intra_gain.fill_(0.5)
    return m

def test_unified_invariance(posenc, q35=False):
    m = tiny_model(posenc=posenc, q35=q35); T, bs = 64, 16; posenc = posenc + (", Qwen3.5 layout" if q35 else "")
    x = torch.randint(0, 500, (2, T + 1), device=DEV)
    seq, *_ = D.make_bd_batch(x, bs, 511, 0.3, 0.8)
    fla = D.HAVE_FLA
    with torch.no_grad():
        D.HAVE_FLA = False  # exact reference kernel: structural check, tight tolerance
        h_ar_ref = m.hidden(x[:, :T]); hc_ref, _ = D.split_streams(m.hidden(seq, D.Layout.train(T, bs, DEV)), T, bs)
        D.HAVE_FLA = fla
        h_ar = m.hidden(x[:, :T])
        h = m.hidden(seq, D.Layout.train(T, bs, DEV)); hc, hn = D.split_streams(h, T, bs)
    err_ref = (h_ar_ref - hc_ref).abs().max().item(); assert err_ref < 2e-4, err_ref
    noise = (h_ar - h_ar_ref).abs().max().item()         # fla's own numerical noise vs the exact kernel
    err = (h_ar - hc).abs().max().item(); assert err < max(2e-3, 3 * noise), (err, noise)
    ok(f"[{posenc}] clean stream of the unified pass == plain causal model (exact kernel {err_ref:.1e}; "
       f"fla {err:.1e} vs fla's own noise {noise:.1e})")
    # noisy block 1 must not change anything except noisy block 1
    seq2 = seq.clone(); nb_idx = torch.arange(2 * bs + 0, 2 * bs + bs, device=DEV)     # N_1 occupies [2bs, 3bs)
    seq2[:, nb_idx] = torch.randint(0, 500, (2, bs), device=DEV)
    with torch.no_grad(): hc2, hn2 = D.split_streams(m.hidden(seq2, D.Layout.train(T, bs, DEV)), T, bs)
    assert (hc2 - hc).abs().max() < 1e-2
    other = torch.ones(T, dtype=torch.bool, device=DEV); other[bs:2 * bs] = False
    assert (hn2[:, other] - hn[:, other]).abs().max() < 1e-2
    assert (hn2[:, bs:2 * bs] - hn[:, bs:2 * bs]).abs().max() > 5e-2
    # a clean token in block 2 must not affect noisy blocks 0..2 (they only see clean blocks < their own)
    seq3 = seq.clone(); seq3[:, 2 * (2 * bs) + bs + 3] = (seq3[:, 2 * (2 * bs) + bs + 3] + 1) % 500  # C_2, offset 3
    with torch.no_grad(): _, hn3 = D.split_streams(m.hidden(seq3, D.Layout.train(T, bs, DEV)), T, bs)
    assert (hn3[:, :3 * bs] - hn[:, :3 * bs]).abs().max() < 1e-2 and (hn3[:, 3 * bs:] - hn[:, 3 * bs:]).abs().max() > 5e-2
    ok(f"[{posenc}] noisy blocks are isolated from each other and only see earlier clean blocks")

def test_infer_layout_matches_train():
    m = tiny_model(); T, bs = 64, 16
    x = torch.randint(0, 500, (1, T + 1), device=DEV)
    seq, *_ = D.make_bd_batch(x, bs, 511, 0.5, 0.5)
    with torch.no_grad():
        _, hn = D.split_streams(m.hidden(seq, D.Layout.train(T, bs, DEV)), T, bs)
        b = 2; P = b * bs
        noisy_blk = seq[:, 2 * b * bs: 2 * b * bs + bs]
        h = m.hidden(torch.cat([x[:, :P], noisy_blk], 1), D.Layout.infer(P, bs, DEV))
    err = (h[:, P:] - hn[:, P:P + bs]).abs().max().item(); assert err < 1e-2, err
    ok(f"inference layout (prefix + 1 block) == training layout for the same block (max err {err:.1e})")

def test_dense_mask():
    L = D.Layout.train(8, 4, "cpu"); M = L.dense_mask()
    # N_0 = idx 0-3, C_0 = 4-7, N_1 = 8-11, C_1 = 12-15
    assert M[0, :4].all() and not M[0, 4:].any()                      # N_0: only itself
    assert M[8, 4:12].all() and not M[8, :4].any() and not M[8, 12:].any()   # N_1: C_0 + N_1
    assert M[13, 4:8].all() and M[13, 12:14].all() and not M[13, 14:].any() and not M[13, :4].any()  # C_1 causal
    ok("flex block-mask rules (clean causal, noisy = earlier clean + own block)")

def test_losses():
    torch.manual_seed(0); N, Dm, V = 300, 32, 97
    h = torch.randn(N, Dm, requires_grad=True); W = torch.randn(V, Dm); ht = torch.randn(N, Dm); Wt = torch.randn(V + 5, Dm)
    tgt = torch.randint(0, V, (N,)); tgt[::7] = -100; w = torch.rand(N) + 0.5
    ce, kl = D.ce_kd(h, W, tgt, w, ht, Wt, 2.0, chunk=64)
    ls = h @ W.T; valid = tgt >= 0
    ce_ref = (F.cross_entropy(ls, tgt.clamp(min=0), reduction="none") * w * valid).sum() / (w * valid).sum()
    pt = ((ht @ Wt[:V].T) / 2).softmax(-1)
    kl_ref = ((pt * (pt.log() - (ls / 2).log_softmax(-1))).sum(-1) * w * valid).sum() / (w * valid).sum() * 4
    assert abs(ce - ce_ref) < 1e-4 and abs(kl - kl_ref) < 1e-4, (ce, ce_ref, kl, kl_ref)
    (ce + kl).backward(); assert torch.isfinite(h.grad).all()
    ok("chunked CE + KD loss == dense reference (weights, ignore_index, vocab mismatch)")

def test_spec_decode_lossless():
    m = tiny_model(); ids = torch.randint(0, 500, (1, 10), device=DEV)
    a, sa = D.generate_ar(m, ids, 40)
    b, sb = D.generate_blocks(m, ids, 40, bs=8, steps=3, verify=True)
    assert torch.equal(a, b), (a, b)
    ok(f"diffusion-draft + AR-verify decode == greedy AR (passes {sb['passes']} vs {sa['passes']}, random weights)")
    e = D.encode(m, ids, bs=None); assert e.shape == (1, 10, 128)
    ok("encoder mode (block-bidirectional embeddings) runs")

def test_muon():
    m = tiny_model(); m.train()
    opt = D.build_optimizer(m, {"optimizer": "muon", "lr": 1e-3, "wd": 0.1})
    x = torch.randint(0, 500, (2, 33), device=DEV)
    l0 = None
    for _ in range(5):
        loss, _ = D.ce_kd(m.hidden(x[:, :32]), m.head_weight(), x[:, 1:]); loss.backward(); opt.step(); opt.zero_grad()
        l0 = l0 or loss.item()
    assert loss.item() < l0
    ok(f"Muon+AdamW optimizer trains ({l0:.3f} -> {loss.item():.3f})")

def write_shards(root, mix, n_shards=6, ntok=40_000):
    d = os.path.join(root, mix); os.makedirs(d, exist_ok=True); rng = np.random.default_rng(0)
    # learnable synthetic data: repeated random 'phrases' so losses visibly fall
    phrases = rng.integers(0, 500, (50, 12))
    def gen(n): return np.concatenate([phrases[rng.integers(0, 50)] for _ in range(n // 12 + 1)])[:n].astype(np.uint32)
    gen(ntok).tofile(os.path.join(d, "val.bin"))
    for i in range(n_shards): gen(ntok).tofile(os.path.join(d, f"train_{i:06d}.bin"))

def test_trainer_resume(hf_path, init="convert", mask_id=500, tag=""):
    data_root = os.path.join(TMP, "data" + tag); write_shards(data_root, "main"); write_shards(data_root, "anneal")
    stages = [
        dict(name="transfer", kind="transfer", tokens=64 * 8 * 12, seq=64, micro_bs=8, batch_tokens=64 * 8, lr=3e-3,
             optimizer="adamw", wd=0.0, warmup=2, mix="main"),
        dict(name="kd", kind="lm", tokens=64 * 8 * 12, seq=64, micro_bs=4, batch_tokens=64 * 8, lr=1e-3, new_lr_mult=2,
             optimizer="adamw", wd=0.1, warmup=2, mix="main", teacher=hf_path, kd_w=0.5),
        dict(name="unified", kind="unified", tokens=64 * 8 * 12, seq=64, micro_bs=4, batch_tokens=64 * 8, lr=1e-3,
             optimizer="muon", wd=0.1, warmup=2, mix="anneal", block=16, t_lo=0.3, t_hi=0.8, teacher=hf_path, kd_w=0.3),
    ]
    def R(t): return dict(init=init, hf_init=hf_path, pattern="uniform", mask_id=mask_id, stages=stages, data_root=data_root,
                          local_dir=os.path.join(TMP, t + tag, "local"), drive_dir=os.path.join(TMP, t + tag, "drive"),
                          cache_dir=os.path.join(TMP, t + tag, "cache"), log_every=4, eval_every=6, ckpt_minutes=1e9,
                          val_batches=2, seed=0, model_over={"grad_ckpt": True}, calibrate_tokens=64 * 8 * 4)
    def final_metrics(t):
        recs = [json.loads(l) for l in open(os.path.join(TMP, t + tag, "drive", "metrics.jsonl"))]
        return [(r["stage"], round(r["val_ce"], 5)) for r in recs if r.get("final")], recs
    D.Trainer(R("straight")).run()
    a, recs = final_metrics("straight")
    at = [r["at"] for r in recs if "at" in r]; assert at[-1] < at[0], at
    # interrupted run: stop mid-transfer, mid-kd (after the stage switch), wipe LOCAL dir (simulated new Colab VM)
    for k in (5, 9, 7, 100):
        t = D.Trainer(R("resumed")); t.run(stop_after_steps=k)
        shutil.rmtree(os.path.join(TMP, "resumed" + tag, "local"), ignore_errors=True)
        shutil.rmtree(os.path.join(TMP, "resumed" + tag, "cache"), ignore_errors=True)
    b, _ = final_metrics("resumed")
    print("   straight:", a, "\n   resumed :", b)
    assert len(a) == len(b) == 3 and all(abs(x[1] - y[1]) < 5e-3 for x, y in zip(a, b)), (a, b)
    ok(f"3-stage {init} run (transfer -> KD -> unified): interrupted 3x + local disk wiped == uninterrupted run")
    if init != "convert": return
    # bf16 optimizer-state checkpoints (half the Drive traffic): resumes, close to the exact run
    for k in (9, 100):  # ckpt_minutes=0: a checkpoint after EVERY step, so training must continue after in-run saves
        r = R("bf16opt"); r["ckpt_opt_dtype"] = "bf16"; r["ckpt_minutes"] = 0; D.Trainer(r).run(stop_after_steps=k)
    c, _ = final_metrics("bf16opt")
    assert all(abs(x[1] - y[1]) < 5e-2 for x, y in zip(a, c)), (a, c)
    m = D.load_model(os.path.join(TMP, "bf16opt", "drive", "model_after_unified.pt"), device=DEV)
    D.generate_blocks(m, torch.randint(0, 500, (1, 8), device=DEV), 16, bs=16, steps=2)
    ok(f"bf16 optimizer-state resume works ({[x[1] for x in c]}); stage export loads and generates")


# ---------------------------------------------------------------------------------------------------------------
# Qwen3.5 base (default path): exact reference, DEEPA initialisation, vision tower
# ---------------------------------------------------------------------------------------------------------------
def hf_torch_only():  # HF picks fla's CUDA kernels whenever fla is installed, even for CPU tensors: use its PyTorch path
    import transformers.models.qwen3_5.modeling_qwen3_5 as MQ
    for fn in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn"):
        f = getattr(MQ, fn); setattr(MQ, fn, getattr(f, "__wrapped__", f))

def tiny_qwen35():
    """A tiny random Qwen3.5 saved exactly like the real checkpoints (LM + vision tower, Qwen3.5 vocabulary size), with
    value heads > key heads (the 4B layout) and non-trivial zero-centred norms."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration
    hf_torch_only(); torch.manual_seed(0)
    text = dict(vocab_size=248320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                linear_value_head_dim=16, linear_conv_kernel_dim=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                 "mrope_section": [2, 1, 1], "mrope_interleaved": True}, tie_word_embeddings=True)
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                  temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16, in_channels=3, deepstack_visual_indexes=[])
    m = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=True)).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n and p.ndim == 1 and "visual" not in n: p.normal_(0, 0.1)
    path = os.path.join(TMP, "tiny_qwen35"); m.save_pretrained(path)
    return m, path

def test_qwen35_exact(hf, path):
    ref = D.build_reference(path, dtype=torch.float32).eval()
    assert ref.c.pattern == "ggga" and ref.c.mask_id == D.QWEN35_MASK_ID
    x = torch.randint(0, 5000, (2, 80))
    with torch.no_grad(): a = hf(input_ids=x).logits; b = ref.logits(x)
    err = (a - b).abs().max().item(); assert err < 1e-4, err
    ok(f"Qwen3.5 reference (GatedDeltaNet + gated partial-RoPE attention) == HF exactly (max |dlogit| = {err:.1e})")

def test_qwen35_to_deepa(path):
    m = D.build_from_qwen35(path, teacher=True, mask_id=D.QWEN35_MASK_ID).eval()
    assert m.c.pattern == "ddda" and m.c.posenc == "alibi" and isinstance(m.blocks[0].teacher_attn, D.Q35GDN)
    assert m.blocks[0].mix.Hm == 4 and m.blocks[0].mix.H == 2                     # memory heads = value heads
    x = torch.randint(0, 5000, (2, 128)); cal = [torch.randint(0, 5000, (2, 128)) for _ in range(4)]
    with torch.no_grad(): before = m.transfer_loss(x)[0].item()
    D.calibrate_from_teacher(m, cal)
    with torch.no_grad(): after = m.transfer_loss(x)[0].item()
    assert after < before, (before, after)
    ok(f"Qwen3.5 -> DEEPA: every GatedDeltaNet becomes a DEEPA layer (attention stays, ALiBi), calibration "
       f"cuts the layer-transfer gap {before:.3f} -> {after:.3f} on held-out tokens")

def test_qwen_vision(hf, path):
    from transformers import AutoImageProcessor
    import deepa_mm as M
    c = M.mm_config(encoder=path, audio_seconds=0.64, n_mels=32, image_size=64)
    assert c["kind"] == "qwen35" and c["tok"]["aud_pad"] == 248076
    enc = M.build_encoder(c, 64).eval()
    arr = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    proc = AutoImageProcessor.from_pretrained("Qwen/Qwen3.5-2B")
    pv = proc(images=[arr], do_resize=False, return_tensors="pt")
    px = (torch.from_numpy(arr).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
    mine, grid = enc.patchify(px)
    assert tuple(pv["image_grid_thw"][0].tolist()) == grid, (pv["image_grid_thw"], grid)
    err_p = (mine - pv["pixel_values"]).abs().max().item(); assert err_p < 1e-5, err_p
    with torch.no_grad():
        ours = enc.encode([(M.IMAGE, px)])[0]
        theirs = hf.model.visual(pv["pixel_values"], grid_thw=pv["image_grid_thw"]).pooler_output
    err = (ours - theirs).abs().max().item(); assert err < 1e-5, err
    mel = M.log_mel(torch.randn(16000), c)[0]
    enc.train(); f = enc.encode([(M.AUDIO, mel), (M.IMAGE, px)])
    assert f[0].shape == (M.n_tokens(c, M.AUDIO), 64) and f[1].shape == (M.n_tokens(c, M.IMAGE), 64)
    f[0].sum().backward(); assert enc.aud_mod.grad is not None and enc.aud_mod.grad.abs().sum() > 0
    ok(f"Qwen3.5 vision tower: our patchify == Qwen's image processor ({err_p:.0e}), features == HF ({err:.0e}); "
       f"audio spectrograms go through the same tower ({f[0].shape[0]} tokens) with a trainable modality vector")

# ---------------------------------------------------------------------------------------------------------------
# shared multimodal encoder
# ---------------------------------------------------------------------------------------------------------------
import deepa_mm as M

def tiny_siglip():
    from transformers import SiglipVisionConfig, SiglipVisionModel
    torch.manual_seed(0)
    cfg = SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=2,
                             image_size=64, patch_size=16)
    m = SiglipVisionModel(cfg).eval(); path = os.path.join(TMP, "tiny_siglip"); m.save_pretrained(path)
    return m, path

def tiny_hf_vocab():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=151936, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=2, num_key_value_heads=1, head_dim=32, tie_word_embeddings=True))
    path = os.path.join(TMP, "tiny_qwen_vocab"); m.save_pretrained(path); return path

def test_siglip_equivalence(hf, path):
    c = M.mm_config(encoder=path, audio_seconds=0.64, n_mels=32)
    enc = M.SharedMMEncoder(c, 96).eval(); enc.load_siglip(path)
    px = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        a = hf(pixel_values=px).last_hidden_state; b = enc.image_features(px)
    err = (a - b).abs().max().item(); assert err < 1e-4, err
    mel = M.log_mel(torch.randn(16000), c); assert mel.shape == (1, 1, 32, 64) and torch.isfinite(mel).all()
    with torch.no_grad(): t_img, t_aud = enc.encode_images(px), enc.encode_audio(mel.repeat(2, 1, 1, 1))
    assert t_img.shape == (2, M.n_tokens(c, M.IMAGE), 96) and t_aud.shape == (2, M.n_tokens(c, M.AUDIO), 96)
    ok(f"shared encoder: SigLIP trunk == HF (max err {err:.1e}); images -> {t_img.shape[1]} tokens, audio -> {t_aud.shape[1]} tokens, same trunk")

def mm_tok(name="Qwen/Qwen3-1.7B-Base"):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)

MM_SIGLIP = dict(tok="Qwen/Qwen3-1.7B-Base", mask=151669, init="convert", train=["mm.aud_stem", "mm.aud_pos", "mm.mod", "mm.merger"],
                 lr_mult={"mm.blocks": 0.1}, extra={})
MM_QWEN35 = dict(tok="Qwen/Qwen3.5-2B", mask=248077, init="qwen35", train=["mm.aud_mod", "mm.vis.merger", "mm.vis.patch_embed"],
                 lr_mult={"mm.vis.blocks": 0.1}, extra=dict(image_size=64))

def test_mm_stream_and_invariance(sig_path, hf_path, fam=MM_SIGLIP):
    tok = mm_tok(fam["tok"]); c = M.mm_config(encoder=sig_path, audio_seconds=0.64, n_mels=32, **fam["extra"]); tk = c["tok"]; MK = fam["mask"]
    spec = [{"name": "syn", "format": "synthetic", "weight": 1.0}]
    a = M.MMStream(spec, tok, c, 128, 2, device=DEV); bs_ = [a.next() for _ in range(3)]; st = a.state_dict(); b4 = a.next(); a.close()
    b = M.MMStream(spec, tok, c, 128, 2, st, device=DEV); nb = b.next(); b.close()
    assert torch.equal(b4[0], nb[0]) and torch.equal(b4[1], nb[1]) and len(b4[2]) == len(nb[2])
    assert all(torch.equal(x[3], y[3]) for x, y in zip(b4[2], nb[2]))
    ok(f"[{c['kind']}] multimodal stream resumes exactly from its saved state (ids, labels and media identical)")
    m = (D.build_from_qwen35(hf_path, mask_id=MK, grad_ckpt=False) if fam["init"] == "qwen35" else
         D.build_from_hf(hf_path, pattern="ddda", mask_id=MK, grad_ckpt=False)).attach_mm(c).to(DEV).eval()
    ids, lab, media = b4; T = 128
    with torch.no_grad():
        Fp = M.media_features(m.mm, media, 2, T, DEV, torch.float32)
        h_ar = m.hidden(ids[:, :T], None, Fp)
        h_ar_nomedia = m.hidden(ids[:, :T])
        maskable = lab[:, :T] & (ids[:, :T] != tk["img_pad"]) & (ids[:, :T] != tk["aud_pad"])
        seq, *_ = D.make_bd_batch(ids, 16, MK, 0.3, 0.8, maskable=maskable)
        hc, _ = D.split_streams(m.hidden(seq, D.Layout.train(T, 16, DEV), Fp), T, 16)
    err = (h_ar - hc).abs().max().item(); assert err < 1e-2, err
    assert (h_ar - h_ar_nomedia).abs().max() > 1e-3                    # media actually reach the LM
    assert not (seq.view(2, -1, 2, 16)[:, :, 0].reshape(2, T)[ids[:, :T] == tk["img_pad"]] == MK).any()  # media never masked
    ids1 = ids[:1, :int(torch.nonzero(lab[0]).min())]                   # prompt up to the answer
    g1, _ = D.generate_ar(m, ids1, 12, mm_pos=Fp[:1]); g2, _ = D.generate_blocks(m, ids1, 12, bs=8, steps=1, mm_pos=Fp[:1])
    assert torch.equal(g1, g2)
    ok(f"[{c['kind']}] media in the unified pass: clean stream == AR ({err:.1e}), media never masked, media-conditioned spec-decode == AR")

def test_mm_trainer(sig_path, hf_path, fam=MM_SIGLIP):
    tag = "_" + fam["init"]
    data_root = os.path.join(TMP, "data_mm" + tag); write_shards(data_root, "main", ntok=200_000)
    # text shards need real-vocab ids < 151936: write_shards uses ids < 500, fine
    stages = [
        dict(name="mm_align", kind="mm", tokens=128 * 4 * 30, seq=128, micro_bs=4, batch_tokens=128 * 4, lr=3e-3,
             optimizer="adamw", wd=0.0, warmup=2, mix="mm", train=fam["train"]),
        dict(name="mm_sft", kind="mm", tokens=128 * 4 * 20, seq=128, micro_bs=2, batch_tokens=128 * 4, lr=3e-3,
             optimizer="adamw", wd=0.1, warmup=2, mix="mm", text_mix="main", text_frac=0.5, lr_mult=fam["lr_mult"],
             block=16, t_lo=0.3, t_hi=0.8, bd_w=0.5),
    ]
    def R(t): return dict(init=fam["init"], hf_init=hf_path, pattern="ddda", mask_id=fam["mask"], stages=stages, data_root=data_root,
                          local_dir=os.path.join(TMP, t + tag, "local"), drive_dir=os.path.join(TMP, t + tag, "drive"),
                          cache_dir=os.path.join(TMP, t + tag, "cache"), log_every=5, eval_every=10, ckpt_minutes=1e9,
                          val_batches=2, seed=0, mm=dict(encoder=sig_path, audio_seconds=0.64, n_mels=32, **fam["extra"]),
                          tokenizer=fam["tok"], mm_mixes={"mm": [{"name": "syn", "format": "synthetic", "weight": 1.0}]})
    D.Trainer(R("mm_straight")).run()
    recs = [json.loads(l) for l in open(os.path.join(TMP, "mm_straight" + tag, "drive", "metrics.jsonl"))]
    al = [r["mm_ce"] for r in recs if r["stage"] == "mm_align" and "mm_ce" in r]
    assert al[-1] < al[0], al                       # frozen random LM: only the projector learns, small drop expected
    sft = [r for r in recs if r["stage"] == "mm_sft" and "mm_ce_bd" in r and "text_ce" in r]; assert sft, recs[-3:]
    assert sft[-1]["mm_ce"] < al[-1] - 1.0, (al[-1], [r["mm_ce"] for r in sft])   # LM unfrozen: answers become learnable
    for k in (7, 20, 100):
        D.Trainer(R("mm_resumed")).run(stop_after_steps=k)
        shutil.rmtree(os.path.join(TMP, "mm_resumed" + tag, "local"), ignore_errors=True)
    f = lambda t: [(r["stage"], round(r["mm_ce"], 4)) for r in map(json.loads, open(os.path.join(TMP, t + tag, "drive", "metrics.jsonl"))) if "mm_ce" in r]
    a, b = f("mm_straight"), f("mm_resumed")
    assert abs(a[-1][1] - b[-1][1]) < 2e-3, (a[-3:], b[-3:])
    ok(f"[{fam['init']}] mm stages (align: only {', '.join(fam['train'])}, mm_ce {al[0]:.2f}->{al[-1]:.2f}; sft: all + diffusion + 50% text replay, "
       f"mm_ce -> {sft[-1]['mm_ce']:.2f}); "
       f"interrupted 3x == uninterrupted ({a[-1][1]})")

if __name__ == "__main__":
    print(f"device={DEV} fla={D.HAVE_FLA} tmp={TMP}")
    test_dense_mask(); test_losses()
    hf, path = tiny_hf(); test_hf_equivalence(hf, path)
    test_gdr()
    test_unified_invariance("rope"); test_unified_invariance("alibi")
    test_unified_invariance("alibi", q35=True); test_unified_invariance("rope", q35=True)
    test_infer_layout_matches_train(); test_spec_decode_lossless(); test_muon()
    q35, qpath = tiny_qwen35(); test_qwen35_exact(q35, qpath); test_qwen35_to_deepa(qpath); test_qwen_vision(q35, qpath)
    test_trainer_resume(qpath, init="qwen35", mask_id=D.QWEN35_MASK_ID, tag="_q35")
    test_mm_stream_and_invariance(qpath, qpath, MM_QWEN35); test_mm_trainer(qpath, qpath, MM_QWEN35)
    test_trainer_resume(path)
    shf, spath = tiny_siglip(); test_siglip_equivalence(shf, spath)
    vpath = tiny_hf_vocab(); test_mm_stream_and_invariance(spath, vpath); test_mm_trainer(spath, vpath)
    print("ALL TESTS PASSED"); shutil.rmtree(TMP, ignore_errors=True)
