"""Background token-shard producer for DEEPA-1B (runs as its own process, survives nothing but resumes everything).

Streams Hugging Face datasets, tokenizes, and writes uint32 shards  <out>/train_000000.bin ...  plus  <out>/val.bin.
Mixing is by TOKENS, deterministically: the next batch always comes from the source furthest below its target share,
so the mix is exact and needs no RNG. After every shard, state.json records each source's stream position
(datasets' IterableDataset.state_dict when available, else a document count for skip()), so a restarted producer
continues exactly where it stopped. It stays at most --ahead shards ahead of the trainer (consumed.json) and deletes
consumed shards unless --keep.

usage: python deepa_data.py --out DIR --tokenizer Qwen/Qwen3-1.7B-Base --mix mix.json [--shard_mtok 64] [--ahead 6]
mix.json: [{"name": "fineweb_edu", "path": "HuggingFaceFW/fineweb-edu", "config": "sample-100BT", "split": "train",
            "format": "text", "field": "text", "weight": 0.5}, ...]
format: text (field) | chat (messages list) | qa (fields "q_field" and "a_field")
"""
import argparse, json, os, sys, time
import numpy as np

def log(*a): print(time.strftime("%H:%M:%S"), "[data]", *a, flush=True)

def atomic_json(path, obj):
    with open(path + ".tmp", "w") as f: json.dump(obj, f)
    os.replace(path + ".tmp", path)

def atomic_bin(path, arr):
    with open(path + ".tmp", "wb") as f: arr.tofile(f)
    os.replace(path + ".tmp", path)

class Source:
    def __init__(s, spec, tok, state):
        from datasets import load_dataset
        s.spec, s.tok, s.name = spec, tok, spec["name"]
        s.ds = load_dataset(spec["path"], spec.get("config"), split=spec.get("split", "train"), streaming=True)
        s.docs = state.get("docs", 0) if state else 0
        s.resumable = hasattr(s.ds, "state_dict") and hasattr(s.ds, "load_state_dict")
        if state and state.get("ds_state") is not None and s.resumable:
            s.ds.load_state_dict(state["ds_state"])
        elif s.docs:
            log(f"{s.name}: no native resume, skipping {s.docs} docs"); s.ds = s.ds.skip(s.docs)
        s.it = iter(s.ds)

    def text(s, ex):
        f = s.spec.get("format", "text")
        if f == "text": return ex.get(s.spec.get("field", "text")) or ""
        if f == "qa": return f"{ex[s.spec['q_field']]}\n\n{ex[s.spec['a_field']]}"
        if f == "chat":
            msgs = ex[s.spec.get("field", "messages")]
            try: return s.tok.apply_chat_template(msgs, tokenize=False)
            except Exception:  # base tokenizers often ship without a template: use Qwen's ChatML
                return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        raise ValueError(f)

    def batch(s, n):
        texts = []
        for _ in range(n):
            try: ex = next(s.it)
            except StopIteration:
                log(f"{s.name}: exhausted, restarting epoch"); s.it = iter(s.ds); ex = next(s.it)
            s.docs += 1; t = s.text(ex)
            if t: texts.append(t)
        return texts

    def state(s):
        st = {"docs": s.docs}
        if s.resumable:
            try: st["ds_state"] = s.ds.state_dict()
            except Exception: pass
        return st

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--tokenizer", required=True); ap.add_argument("--mix", required=True)
    ap.add_argument("--shard_mtok", type=float, default=64); ap.add_argument("--val_mtok", type=float, default=4)
    ap.add_argument("--ahead", type=int, default=6); ap.add_argument("--keep", action="store_true")
    ap.add_argument("--max_shards", type=int, default=10 ** 9); ap.add_argument("--docs_per_batch", type=int, default=64)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer); eos = tok.eos_token_id
    mix = json.load(open(a.mix)) if os.path.exists(a.mix) else json.loads(a.mix)
    sp = os.path.join(a.out, "state.json")
    state = json.load(open(sp)) if os.path.exists(sp) else {"next_shard": 0, "emitted": {}, "sources": {}, "val_done": False}
    sources, weights = [], []
    for spec in mix:
        try:
            sources.append(Source(spec, tok, state["sources"].get(spec["name"]))); weights.append(float(spec["weight"]))
            log(f"source {spec['name']} ready (weight {spec['weight']}, native resume={sources[-1].resumable})")
        except Exception as e:
            log(f"WARNING: source {spec['name']} failed to load and is skipped: {e!r}")
    assert sources, "no data source could be loaded"
    w = np.array(weights) / sum(weights)
    emitted = np.array([state["emitted"].get(s.name, 0) for s in sources], dtype=np.float64)

    def fill(target):
        buf, n = [], 0
        while n < target:
            i = int(np.argmin(emitted - w * emitted.sum()))       # furthest below its share
            for ids in tok(sources[i].batch(a.docs_per_batch), add_special_tokens=False)["input_ids"]:
                ids.append(eos); buf.append(np.asarray(ids, dtype=np.uint32)); n += len(ids); emitted[i] += len(ids)
        return np.concatenate(buf)

    def save_state():
        state["emitted"] = {s.name: float(e) for s, e in zip(sources, emitted)}
        state["sources"] = {s.name: s.state() for s in sources}
        atomic_json(sp, state)

    if not state["val_done"]:
        atomic_bin(os.path.join(a.out, "val.bin"), fill(a.val_mtok * 1e6)); state["val_done"] = True; save_state()
        log(f"val.bin written ({a.val_mtok}M tokens)")
    t0, tok0 = time.time(), emitted.sum()
    while state["next_shard"] < a.max_shards:
        try: consumed = json.load(open(os.path.join(a.out, "consumed.json")))["shard"]
        except Exception: consumed = -1
        if not a.keep:
            for i in range(0, consumed - 1):
                f = os.path.join(a.out, f"train_{i:06d}.bin")
                if os.path.exists(f): os.remove(f)
        if state["next_shard"] - consumed > a.ahead:
            time.sleep(20); continue
        i = state["next_shard"]
        atomic_bin(os.path.join(a.out, f"train_{i:06d}.bin"), fill(a.shard_mtok * 1e6))
        state["next_shard"] = i + 1; save_state()
        rate = (emitted.sum() - tok0) / (time.time() - t0)
        share = " ".join(f"{s.name}={e / emitted.sum():.2f}" for s, e in zip(sources, emitted))
        log(f"shard {i} written | {emitted.sum() / 1e6:.1f}M tokens total | {rate / 1e3:.0f}k tok/s | {share}")
    log("max_shards reached, exiting")

if __name__ == "__main__":
    main()
