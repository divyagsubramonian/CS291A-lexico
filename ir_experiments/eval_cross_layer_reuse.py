"""
DeepSeek CSA2-style cross-layer reuse of token selections, measured on the MIDDLE of the context.

Setup (like DeepSeek's indexer): each layer picks ONE set of k tokens shared by all its heads.
The first 4 tokens (sink) and the last 128 (Lexico's uncompressed buffer) are always kept, so
selection and all metrics only concern the middle tokens (the part retrieval is responsible for).

Selection sources
  exact: top-k middle tokens by head-averaged exact attention (ceiling)
  index m=...: top-k middle tokens by head-averaged attention from the atom inverted index
  random: expected value of k random middle tokens (floor)

Reuse schedules (r)
  r=1 every layer selects for itself; r=2 / r=4 a layer selects, the next r-1 layers reuse it.

Metrics (per layer, averaged)
  mid_cov: share of each head's middle-of-context attention that lands on the selected tokens
  needle: needle tokens in the selection (layers where exact own-layer selection has the needle)
  gold_rec: share of attention on gold HotpotQA passages that lands on the selected tokens
  overlap: |S_l intersect S_l'| / k between layers, exact selection (heatmap)

Usage:
  python eval_cross_layer_reuse.py --cache $S/caches/niah/niah_8k_d50.pt --dict <s8 dict> --s 16 --out_prefix $S/ir_results/reuse/niah_8k
"""
import argparse, json, math, os, time
from collections import defaultdict
import torch

p = argparse.ArgumentParser()
p.add_argument("--cache", required=True, nargs="+")
p.add_argument("--dict", required=True)
p.add_argument("--s", type=int, default=16)
p.add_argument("--m", default="256,1024")
p.add_argument("--k", default="128,512")
p.add_argument("--r", default="1,2,4")
p.add_argument("--buffer", type=int, default=128)
p.add_argument("--sink", type=int, default=4)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--out_prefix", required=True)
args = p.parse_args()
dev = args.device
os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
t0 = time.time()

Dall = torch.load(args.dict, map_location="cpu", weights_only=False).float()
N, s = Dall.shape[-1], args.s
ms = [int(x) for x in args.m.split(",")]
ks = [int(x) for x in args.k.split(",")]
rs = [int(x) for x in args.r.split(",")]
NEG = float("-inf")


def omp(X, D, s):
    n = X.shape[0]
    Dt = D.t().contiguous()
    rows = torch.arange(n, device=X.device)[:, None]
    idx = torch.zeros(n, s, dtype=torch.long, device=X.device)
    r = X.clone()
    for it in range(s):
        corr = (r @ D).abs()
        if it:
            corr[rows, idx[:, :it]] = -1.0
        idx[:, it] = corr.argmax(-1)
        A = Dt[idx[:, : it + 1]]
        Gm = A @ A.transpose(1, 2) + 1e-6 * torch.eye(it + 1, device=X.device)
        coef = torch.linalg.solve(Gm, A @ X.unsqueeze(-1))
        r = X - (A.transpose(1, 2) @ coef).squeeze(-1)
    return idx, coef.squeeze(-1)


def recon(D, idx, coef):
    return (D.t()[idx] * coef.unsqueeze(-1)).sum(1)


# layout check (same as eval_atom_index.py)
C0 = torch.load(args.cache[0], map_location="cpu", weights_only=False)
Xt = C0["keys"][1, 0, : min(C0["T"], 2048)].float().to(dev)
err = {}
for order in ["interleaved", "blocked"]:
    D = (Dall[2] if order == "interleaved" else Dall[1]).to(dev)
    i, c = omp(Xt, D, s)
    err[order] = ((Xt - recon(D, i, c)).norm(dim=-1) / Xt.norm(dim=-1)).mean().item()
order = min(err, key=err.get)
key_dict = (lambda l: Dall[2 * l]) if order == "interleaved" else (lambda l: Dall[l])
print(f"layout {order} {err} | s={s} | {len(args.cache)} cache(s)")
L = C0["keys"].shape[0]
del C0


def topk_mid(score, mid, k):
    sc = score.masked_fill(~mid, NEG)
    kk = min(k, sc.shape[-1])
    top = sc.topk(kk, -1).indices
    return torch.zeros_like(mid).scatter_(1, top, True) & mid


rows = []
overlap_sum = {k: torch.zeros(L, L) for k in ks}
overlap_n = 0

for ci, path in enumerate(args.cache):
    C = torch.load(path, map_location="cpu", weights_only=False)
    _, Hkv, T, d = C["keys"].shape
    G = C["num_kv_groups"]
    scale = 1.0 / math.sqrt(d)
    qpos = torch.tensor(C["query_pos"], device=dev)
    nq = qpos.numel()
    pos = torch.arange(T, device=dev)
    M = pos[None, :] <= qpos[:, None]
    mid = (pos[None, :] >= args.sink) & (pos[None, :] <= qpos[:, None] - args.buffer) & M
    n_mid = mid.sum(-1).float()
    is_hotpot = C.get("task") == "hotpot"
    magic = torch.tensor(C.get("magic_pos", []), dtype=torch.long, device=dev)
    use_needle = magic.numel() > 0 and not is_hotpot
    gold = None
    if C.get("passages"):
        gold = torch.zeros(T, dtype=torch.bool, device=dev)
        for psg in C["passages"]:
            if psg["gold"]:
                gold[psg["start"]:psg["end"]] = True

    sources = ["exact"] + [f"index_m{m}" for m in ms]
    sel = {(src, k): [] for src in sources for k in ks}       # per layer: [nq, T] bool
    touched = {m: [] for m in ms}

    for l in range(L):
        D = key_dict(l).to(dev)
        A, P = [], {m: [] for m in ms}
        for h in range(Hkv):
            K = C["keys"][l, h].float().to(dev)
            idx, coef = omp(K, D, s)
            for g in range(G):
                Q = C["queries"][l, h * G + g].float().to(dev)
                A.append((Q @ K.t() * scale).masked_fill(~M, NEG).softmax(-1))
                a = Q @ D
                contrib = coef[None] * a[:, idx]
                for m in ms:
                    hitm = torch.zeros(nq, N, dtype=torch.bool, device=dev).scatter_(1, a.abs().topk(m, -1).indices, True)
                    hit = hitm[:, idx]
                    cand = hit.any(-1) & M
                    sc = ((contrib * hit).sum(-1) * scale).masked_fill(~cand, NEG)
                    P[m].append(torch.nan_to_num(sc.softmax(-1), nan=0.0))
                    if g == 0:
                        touched[m].append((hit.sum((1, 2)).float() / (T * s)).mean().item())
        A = torch.stack(A)                                     # [H, nq, T]
        mid_mass = (A * mid).sum(-1).clamp(min=1e-9)           # [H, nq]
        pooled = {"exact": A.mean(0), **{f"index_m{m}": torch.stack(P[m]).mean(0) for m in ms}}
        for src in sources:
            for k in ks:
                sel[(src, k)].append(topk_mid(pooled[src], mid, k))

        for k in ks:
            own = sel[("exact", k)][l]
            needle_layer = use_needle and own[-1, magic].float().mean().item() >= 0.5

            def metrics(S):
                out = {"mid_cov": ((A * (S & mid)).sum(-1) / mid_mass).mean().item()}
                out["needle"] = S[-1, magic].float().mean().item() if needle_layer else float("nan")
                if gold is not None:
                    gm = gold & mid[-1]
                    tot = (A[:, -1] * gm).sum().item()
                    out["gold_rec"] = (A[:, -1] * (S[-1] & gm)).sum().item() / tot if tot > 0 else float("nan")
                return out

            # random floor (expected values)
            rows.append({"cache": os.path.basename(path), "layer": l, "source": "random", "r": 1, "k": k,
                         "mid_cov": (k / n_mid).clamp(max=1).mean().item(),
                         "needle": min(1.0, k / n_mid[-1].item()) if needle_layer else float("nan"),
                         "gold_rec": min(1.0, k / n_mid[-1].item()) if gold is not None else float("nan"),
                         "touched": 0.0, "lookups_saved": 0.0})
            for src in sources:
                for r in rs:
                    srcl = l - (l % r)
                    row = {"cache": os.path.basename(path), "layer": l, "source": src, "r": r, "k": k,
                           **metrics(sel[(src, k)][srcl]),
                           "touched": touched[int(src.split("m")[-1])][srcl] if src != "exact" else float("nan"),
                           "lookups_saved": 1 - math.ceil(L / r) / L}
                    rows.append(row)
    for k in ks:
        Ss = torch.stack(sel[("exact", k)]).float()            # [L, nq, T]
        overlap_sum[k] += (torch.einsum("lqt,mqt->lmq", Ss, Ss).mean(-1) / k).cpu()
    overlap_n += 1
    print(f"[{ci+1}/{len(args.cache)}] {os.path.basename(path)} T={T} ({time.time()-t0:.0f}s)")
    del C

# ---- summarize ----
nanmean = lambda xs: (lambda v: sum(v) / len(v) if v else float("nan"))([x for x in xs if x == x])
agg = defaultdict(lambda: defaultdict(list))
for r_ in rows:
    key = (r_["k"], r_["source"], r_["r"])
    for f in ["mid_cov", "needle", "gold_rec", "touched", "lookups_saved"]:
        agg[key][f].append(r_.get(f, float("nan")))
src_order = {"exact": 0, "random": 99}
summary = []
for (k, src, r), v in sorted(agg.items(), key=lambda x: (x[0][0], src_order.get(x[0][1], 1), x[0][1], x[0][2])):
    summary.append({"k": k, "source": src, "r": r, **{f: nanmean(v[f]) for f in v}})

overlap = {k: (overlap_sum[k] / overlap_n) for k in ks}
adjacent = {k: [overlap[k][l, l + 1].item() for l in range(L - 1)] for k in ks}
json.dump({"summary": summary, "adjacent_overlap": adjacent, "s": s, "caches": args.cache, "layout": order},
          open(args.out_prefix + "_summary.json", "w"), indent=2)
torch.save({"overlap": overlap, "rows": rows}, args.out_prefix + "_detail.pt")

has_n = any(r_["needle"] == r_["needle"] for r_ in summary)
has_g = any(r_.get("gold_rec", float("nan")) == r_.get("gold_rec", float("nan")) for r_ in summary)
print(f"\n{'k':>4s} {'source':12s} {'r':>2s} {'saved':>6s} {'touched':>7s} {'midCov':>7s}"
      + (f" {'needle':>7s}" if has_n else "") + (f" {'goldRec':>7s}" if has_g else ""))
for x in summary:
    line = (f"{x['k']:4d} {x['source']:12s} {x['r']:2d} {x['lookups_saved']:6.0%} "
            f"{x['touched']:7.3f} {x['mid_cov']:7.3f}")
    if has_n: line += f" {x['needle']:7.3f}"
    if has_g: line += f" {x['gold_rec']:7.3f}"
    print(line)
for k in ks:
    a = adjacent[k]
    print(f"\nadjacent-layer overlap (exact, k={k}): mean {sum(a)/len(a):.2f} | "
          + " ".join(f"{v:.2f}" for v in a))
print(f"done in {time.time()-t0:.0f}s -> {args.out_prefix}_*")
