from __future__ import annotations
import argparse, json, math, random, sys, time, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import split_sentences, stems

HF = "https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/main/squad_v2/"
STUDENT = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
TEACHER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def ensure(path: Path, name: str):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True); print("downloading", name, flush=True)
        urllib.request.urlretrieve(HF + name, path)


class Article:
    """All sentences of one article plus a BM25 index over them."""
    def __init__(self, sents):
        self.sents = sents; self.docs = [stems(s) for s in sents]; self.N = len(sents)
        self.avg = sum(map(len, self.docs)) / max(self.N, 1); self.post = {}
        for i, d in enumerate(self.docs):
            tf = {}
            for t in d: tf[t] = tf.get(t, 0) + 1
            for t, c in tf.items(): self.post.setdefault(t, []).append((i, c))

    def top(self, question, k):
        sc = {}
        for t in set(stems(question)):
            p = self.post.get(t)
            if not p: continue
            idf = math.log(1 + (self.N - len(p) + .5) / (len(p) + .5))
            for i, tf in p:
                sc[i] = sc.get(i, 0) + idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * len(self.docs[i]) / self.avg))
        return [i for i, _ in sorted(sc.items(), key=lambda kv: -kv[1])[:k]]


def build_groups(data: Path, split: str, K: int, max_q: int | None, seed=0):
    f = data / f"sq2_{split}.parquet"
    ensure(f, ("train" if split == "train" else "validation") + "-00000-of-00001.parquet")
    df = pd.read_parquet(f)
    arts, ctx_sents = {}, {}
    for title, g in df.groupby("title", sort=False):
        sents, offs_by_ctx = [], {}
        for c in dict.fromkeys(g.context.tolist()):
            ss = split_sentences(c); pos = 0; lst = []
            for s in ss:
                k = c.find(s, pos); k = pos if k < 0 else k; lst.append((len(sents), k, k + len(s))); sents.append(s); pos = k + len(s)
            offs_by_ctx[c] = lst
        arts[title] = Article(sents); ctx_sents[title] = offs_by_ctx
    rows = list(df.itertuples())
    random.Random(seed).shuffle(rows)
    if max_q: rows = rows[:max_q]
    groups = []
    for r in rows:
        A = arts[r.title]; cand = A.top(r.question, K); gold = -1
        txt = r.answers["text"]
        if len(txt):
            st = int(r.answers["answer_start"][0])
            gi = next((i for i, a, b in ctx_sents[r.title][r.context] if a <= st < b + 1), None)
            if gi is None: continue
            if gi not in cand: cand = cand[:-1] + [gi] if len(cand) >= K else cand + [gi]
            gold = cand.index(gi)
        if not cand: continue
        groups.append({"q": r.question, "c": [A.sents[i] for i in cand], "gold": gold, "title": r.title})
    return groups


@torch.no_grad()
def score_pairs(model, tok, pairs, dev, bs=512, half=False):
    model.eval(); out = np.zeros(len(pairs), dtype=np.float32); order = np.argsort([len(a) + len(b) for a, b in pairs])
    for i in range(0, len(pairs), bs):
        idx = order[i:i + bs]
        b = tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            out[idx] = model(**b).logits[:, 0].float().cpu().numpy()
    return out


def evaluate(model, tok, groups, dev):
    pairs = [(g["q"], c) for g in groups for c in g["c"]]; z = score_pairs(model, tok, pairs, dev)
    p = 0; hit = n = 0; ans, un = [], []
    for g in groups:
        k = len(g["c"]); zz = z[p:p + k]; p += k
        if g["gold"] >= 0:
            n += 1; hit += int(np.argmax(zz[:5]) == g["gold"] if g["gold"] < 5 else False); ans.append(zz.max())
        else:
            un.append(zz.max())
    ans, un = np.array(ans), np.array(un)
    auc = float((ans[:, None] > un[None, :]).mean()) if len(un) and len(ans) else float("nan")
    return {"top1": hit / max(n, 1), "auc": auc, "answerable_above0": float((ans > 0).mean()), "unanswerable_above0": float((un > 0).mean()) if len(un) else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--data", default="data_squad")
    ap.add_argument("--questions", type=int, default=0); ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gq", type=int, default=48, help="questions per batch")
    ap.add_argument("--w_point", type=float, default=1.0); ap.add_argument("--w_list", type=float, default=1.0); ap.add_argument("--w_dist", type=float, default=1.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); dev = a.device
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); data = Path(a.data)
    t0 = time.time()
    train = build_groups(data, "train", a.K, a.questions or None)
    val = build_groups(data, "validation", 5, 3000 if not a.questions else 150, seed=5)
    print(f"train groups {len(train)} (answerable {sum(g['gold']>=0 for g in train)})  val groups {len(val)}  prep {time.time()-t0:.0f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(STUDENT)
    # teacher logits for every training pair (cached)
    tcache = out / "teacher.npy"
    pairs = [(g["q"], c) for g in train for c in g["c"]]
    if tcache.exists() and len(np.load(tcache)) == len(pairs):
        T = np.load(tcache)
    else:
        teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER).to(dev).eval()
        t1 = time.time(); T = score_pairs(teacher, AutoTokenizer.from_pretrained(TEACHER), pairs, dev); np.save(tcache, T); del teacher
        print(f"teacher scored {len(pairs)} pairs in {time.time()-t1:.0f}s", flush=True)
    p = 0
    for g in train:
        g["t"] = T[p:p + len(g["c"])]; p += len(g["c"])

    model = AutoModelForSequenceClassification.from_pretrained(STUDENT).to(dev)
    base = evaluate(model, tok, val, dev); print("BEFORE", json.dumps(base), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    spe = math.ceil(len(train) / a.gq); total = spe * a.epochs; step = 0; best = -1; hist = [{"epoch": 0, **base}]
    for ep in range(a.epochs):
        random.shuffle(train); model.train()
        for b in range(0, len(train), a.gq):
            gs = train[b:b + a.gq]
            prs = [(g["q"], c) for g in gs for c in g["c"]]
            enc = tok([x[0] for x in prs], [x[1] for x in prs], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
            lr = a.lr * min(1, (step + 1) / 200) * max(0.02, 1 - step / total)
            for pg in opt.param_groups: pg["lr"] = lr
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
                z = model(**enc).logits[:, 0].float()
            lp = ll = ld = 0.0; p = 0; nl = 0
            for g in gs:
                k = len(g["c"]); zz = z[p:p + k]; p += k
                y = torch.zeros(k, device=dev)
                if g["gold"] >= 0:
                    y[g["gold"]] = 1
                    ll = ll + F.cross_entropy(zz[None], torch.tensor([g["gold"]], device=dev))
                    tt = torch.tensor(g["t"], device=dev)
                    ld = ld + F.kl_div(F.log_softmax(zz, 0), F.softmax(tt, 0), reduction="sum"); nl += 1
                lp = lp + F.binary_cross_entropy_with_logits(zz, y, pos_weight=torch.tensor(3.0, device=dev))
            loss = a.w_point * lp / len(gs) + (a.w_list * ll + a.w_dist * ld) / max(nl, 1)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{total} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
        ev = evaluate(model, tok, val, dev); ev["epoch"] = ep + 1; hist.append(ev); print("EVAL", json.dumps(ev), flush=True)
        # keep the epoch with the best mix of ranking and answerable/unanswerable separation
        score = ev["top1"] + ev["auc"]
        if score > best:
            best = score; model.save_pretrained(out / "best"); tok.save_pretrained(out / "best")
        json.dump(hist, open(out / "history.json", "w"), indent=1)
    print("done in %.0fs, best saved to %s" % (time.time() - t0, out / "best"))


if __name__ == "__main__":
    main()
