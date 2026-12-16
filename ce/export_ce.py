import sys, json, struct, base64, copy
import numpy as np, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

name = sys.argv[1] if len(sys.argv) > 1 else "cross-encoder/ms-marco-TinyBERT-L-2-v2"
out = sys.argv[2] if len(sys.argv) > 2 else "out/ce"
MAXPOS = 192
m = AutoModelForSequenceClassification.from_pretrained(name).eval()
tok = AutoTokenizer.from_pretrained(name)
sd = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
cfg = m.config
L = cfg.num_hidden_layers


def q8(w):
    s = np.abs(w).max(1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.round(w / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


tensors, blobs, deq = [], [], {}


def add(name_, arr, kind):
    arr = np.asarray(arr, dtype=np.float32)
    if kind == "q8":
        q, s = q8(arr); blobs.append(q.tobytes()); blobs.append(s.tobytes()); deq[name_] = q.astype(np.float32) * s[:, None]
        tensors.append({"name": name_, "kind": "q8", "shape": list(arr.shape)})
    else:
        blobs.append(arr.astype("<f4").tobytes()); deq[name_] = arr
        tensors.append({"name": name_, "kind": "f32", "shape": list(arr.shape)})


E = "bert.embeddings."
add("word", sd[E + "word_embeddings.weight"], "q8")
add("pos", sd[E + "position_embeddings.weight"][:MAXPOS], "q8")
add("type", sd[E + "token_type_embeddings.weight"], "f32")
add("emb_ln_w", sd[E + "LayerNorm.weight"], "f32"); add("emb_ln_b", sd[E + "LayerNorm.bias"], "f32")
for l in range(L):
    p = f"bert.encoder.layer.{l}."
    for nm, key in [("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"), ("o", "attention.output.dense"),
                    ("i", "intermediate.dense"), ("o2", "output.dense")]:
        add(f"l{l}_{nm}_w", sd[p + key + ".weight"], "q8"); add(f"l{l}_{nm}_b", sd[p + key + ".bias"], "f32")
    add(f"l{l}_ln1_w", sd[p + "attention.output.LayerNorm.weight"], "f32"); add(f"l{l}_ln1_b", sd[p + "attention.output.LayerNorm.bias"], "f32")
    add(f"l{l}_ln2_w", sd[p + "output.LayerNorm.weight"], "f32"); add(f"l{l}_ln2_b", sd[p + "output.LayerNorm.bias"], "f32")
add("pool_w", sd["bert.pooler.dense.weight"], "f32"); add("pool_b", sd["bert.pooler.dense.bias"], "f32")
add("cls_w", sd["classifier.weight"], "f32"); add("cls_b", sd["classifier.bias"], "f32")

vocab = [t for t, _ in sorted(tok.get_vocab().items(), key=lambda kv: kv[1])]
assert len(vocab) == cfg.vocab_size and not any("\n" in t for t in vocab)
header = {"v": 1, "layers": L, "hidden": cfg.hidden_size, "heads": cfg.num_attention_heads, "ff": cfg.intermediate_size,
          "vocab": len(vocab), "maxpos": MAXPOS, "eps": cfg.layer_norm_eps, "lower": True, "unk": tok.unk_token_id,
          "cls": tok.cls_token_id, "sep": tok.sep_token_id, "tensors": tensors}
hb = json.dumps(header).encode(); vb = "\n".join(vocab).encode("utf-8")
blob = b"ACE1" + struct.pack("<I", len(hb)) + hb + struct.pack("<I", len(vb)) + vb + b"".join(blobs)
import os; os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
open(out + ".bin", "wb").write(blob); open(out + ".b64", "w").write(base64.b64encode(blob).decode())
print("blob %.2f MB, base64 %.2f MB, params %.2fM" % (len(blob) / 1e6, len(blob) * 4 / 3 / 1e6, sum(v.size for v in sd.values()) / 1e6))

# reference scores: float32 original and the dequantised copy (what the JS should reproduce)
md = copy.deepcopy(m)
with torch.no_grad():
    sdq = md.state_dict()
    sdq[E + "word_embeddings.weight"].copy_(torch.tensor(deq["word"]))
    sdq[E + "position_embeddings.weight"][:MAXPOS].copy_(torch.tensor(deq["pos"]))
    for l in range(L):
        p = f"bert.encoder.layer.{l}."
        for nm, key in [("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"), ("o", "attention.output.dense"), ("i", "intermediate.dense"), ("o2", "output.dense")]:
            sdq[p + key + ".weight"].copy_(torch.tensor(deq[f"l{l}_{nm}_w"]))
md.eval()
pairs = json.load(open("ce/parity_pairs.json")) if os.path.exists("ce/parity_pairs.json") else []
ref = []
with torch.no_grad():
    for q, s in pairs:
        b = tok(q, s, truncation=True, max_length=128, return_tensors="pt")
        ref.append({"q": q, "s": s, "ids": b["input_ids"][0].tolist(), "fp32": float(m(**b).logits[0, 0]), "deq": float(md(**b).logits[0, 0])})
json.dump(ref, open(out + ".ref.json", "w"))
print("reference pairs", len(ref))
