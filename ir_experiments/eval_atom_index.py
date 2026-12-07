"""
Compress captured keys with a Lexico dictionary (OMP), build the atom inverted index,
retrieve top-k tokens by walking only the top-m atoms' posting lists, and compare against exact attention.

Methods per (layer, query head, k):
  oracle       true top-k under exact attention (ceiling)
  lexico_scan  Lexico's own full scan over compressed keys (index with every atom)
  index        walk posting lists of the m atoms with largest |q • d_i|
  index+buf    index top-k UNION last 128 tokens (Lexico keeps those uncompressed)
  recent       last k tokens
  sink_recent  first 4 tokens + last k-4 tokens (StreamingLLM-style)

Several --cache files are pooled into one summary (e.g. 30 HotpotQA examples).

Usage:
  python eval_atom_index.py --cache $S/caches/niah/niah_8k_d50.pt --dict <dict.pt> --s 16 --out_prefix $S/ir_results/x
  python eval_atom_index.py --cache $S/caches/hotpot/*.pt --dict <dict.pt> --s 16 --out_prefix $S/ir_results/hotpot_s16
"""
import argparse, csv, json, math, os, time
from collections import defaultdict
import torch

p = argparse.ArgumentParser()
p.add_argument("--cache", required=True, nargs="+")
p.add_argument("--dict", required=True)
p.add_argument("--s", type=int, default=16)
p.add_argument("--m", default="16,64,256,1024")
p.add_argument("--k", default="32,128,512")
p.add_argument("--buffer", type=int, default=128)
p.add_argument("--layers", default="all")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--save_codes", action="store_true", help="save OMP codes (only with a single --cache)")
p.add_argument("--out_prefix", required=True)
args = p.parse_args()
dev = args.device
os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
t0 = time.time()

Dall = torch.load(args.dict, map_location="cpu", weights_only=False).float()   # [2L, d, N] unit-norm columns
N = Dall.shape[-1]
s = args.s
ms = [int(x) for x in args.m.split(",")]
ks = [int(x) for x in args.k.split(",")]
NEG = float("-inf")


def omp(X, D, s):
    """Batched orthogonal matching pursuit. X [n,d], D [d,N] -> idx [n,s], coef [n,s]."""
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


def topk_mask(scores, k):
    k = min(k, scores.shape[-1])
    top = scores.topk(k, -1).indices
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(1, top, True) & torch.isfinite(scores)


def key_dict(l, order):
    return Dall[2 * l] if order == "interleaved" else Dall[l]


# ---- layout check on the first cache ----
C0 = torch.load(args.cache[0], map_location="cpu", weights_only=False)
Xt = C0["keys"][1, 0, : min(C0["T"], 2048)].float().to(dev)
layout_err = {}
for order in ["interleaved", "blocked"]:
    D = key_dict(1, order).to(dev)
    i, c = omp(Xt, D, s)
    layout_err[order] = ((Xt - recon(D, i, c)).norm(dim=-1) / Xt.norm(dim=-1)).mean().item()
order = min(layout_err, key=layout_err.get)
print(f"dict {tuple(Dall.shape)} s={s} | layout check {layout_err} -> '{order}' | {len(args.cache)} cache file(s)")
del C0

rows_out, recon_all = [], defaultdict(list)
post_hist = torch.zeros(N)
n_heads_total = 0

for ci, path in enumerate(args.cache):
    C = torch.load(path, map_location="cpu", weights_only=False)
    L, Hkv, T, d = C["keys"].shape
    G = C["num_kv_groups"]
    layers = list(range(L)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    scale = 1.0 / math.sqrt(d)
    qpos = torch.tensor(C["query_pos"], device=dev)
    nq = qpos.numel()
    pos = torch.arange(T, device=dev)
    M = pos[None, :] <= qpos[:, None]
    magic = torch.tensor(C.get("magic_pos", []), dtype=torch.long, device=dev)
    distr = torch.tensor(C.get("distractor_pos", []), dtype=torch.long, device=dev)
    passages = C.get("passages")
    if passages:
        gold_mask = torch.zeros(T, dtype=torch.bool, device=dev)
        for psg in passages:
            if psg["gold"]:
                gold_mask[psg["start"]:psg["end"]] = True
        gold_ps = [(psg["start"], psg["end"]) for psg in passages if psg["gold"]]
    buf = (pos[None, :] > qpos[:, None] - args.buffer) & M
    sink = (pos[None, :] < 4).expand(nq, T)
    if args.save_codes and len(args.cache) == 1:
        codes_idx = torch.zeros(L, Hkv, T, s, dtype=torch.int16)
        codes_coef = torch.zeros(L, Hkv, T, s, dtype=torch.float16)

    for l in layers:
        D = key_dict(l, order).to(dev)
        for h in range(Hkv):
            K = C["keys"][l, h].float().to(dev)
            idx, coef = omp(K, D, s)
            recon_all[l].append(((K - recon(D, idx, coef)).norm(dim=-1) / K.norm(dim=-1)).mean().item())
            post_hist += torch.bincount(idx.flatten(), minlength=N).float().cpu()
            if args.save_codes and len(args.cache) == 1:
                codes_idx[l, h] = idx.to(torch.int16).cpu(); codes_coef[l, h] = coef.to(torch.float16).cpu()

            for g in range(G):
                qh = h * G + g
                n_heads_total += 1
                Q = C["queries"][l, qh].float().to(dev)
                exact = (Q @ K.t() * scale).masked_fill(~M, NEG)
                attn = exact.softmax(-1)
                a = Q @ D
                contrib = coef[None] * a[:, idx]
                lex = (contrib.sum(-1) * scale).masked_fill(~M, NEG)
                walked = {}
                for m in ms:
                    sel = torch.zeros(nq, N, dtype=torch.bool, device=dev).scatter_(1, a.abs().topk(m, -1).indices, True)
                    hit = sel[:, idx]
                    cand = hit.any(-1) & M
                    walked[m] = (((contrib * hit).sum(-1) * scale).masked_fill(~cand, NEG),
                                 (hit.sum((1, 2)).float() / (T * s)).mean().item())

                for k in ks:
                    tm = topk_mask(exact, k)
                    needle_true = tm[-1, magic].float().mean().item() if magic.numel() else float("nan")

                    def record(method, m, sm, touched):
                        r = {"cache": os.path.basename(path), "layer": l, "kv_head": h, "q_head": qh,
                             "method": method, "m": m, "k": k,
                             "recall": ((sm & tm).sum(-1).float() / tm.sum(-1).clamp(min=1)).mean().item(),
                             "mass": (attn * sm).sum(-1).mean().item(),
                             "touched": touched, "needle_true": needle_true,
                             "needle_hit": sm[-1, magic].float().mean().item() if magic.numel() else float("nan"),
                             "distractor_hit": sm[-1, distr].float().mean().item() if distr.numel() else float("nan")}
                        if passages:
                            last = sm[-1]
                            r["gold_prec"] = ((last & gold_mask).sum() / last.sum().clamp(min=1)).item()
                            r["passage_recall"] = sum(bool(last[a_:b_].any()) for a_, b_ in gold_ps) / len(gold_ps)
                            r["gold_mass"] = attn[-1][last & gold_mask].sum().item()
                        rows_out.append(r)

                    record("oracle", 0, tm, 0.0)
                    record("lexico_scan", N, topk_mask(lex, k), 1.0)
                    record("recent", 0, (pos[None, :] > qpos[:, None] - k) & M, 0.0)
                    record("sink_recent", 0, (sink | (pos[None, :] > qpos[:, None] - (k - 4))) & M, 0.0)
                    for m in ms:
                        sc, touched = walked[m]
                        im = topk_mask(sc, k)
                        record("index", m, im, touched)
                        record("index+buf", m, im | buf, touched)
        if len(args.cache) == 1:
            print(f"layer {l:2d}  recon err {sum(recon_all[l][-Hkv:])/Hkv:.3f}  ({time.time()-t0:.0f}s)")

    if args.save_codes and len(args.cache) == 1:
        torch.save({"idx": codes_idx, "coef": codes_coef, "layout": order, "s": s}, args.out_prefix + "_codes.pt")
    print(f"[{ci+1}/{len(args.cache)}] {os.path.basename(path)} T={T} correct={C.get('correct')} ({time.time()-t0:.0f}s)")
    del C

# ---- save + summarize ----
fields = sorted({f for r in rows_out for f in r}, key=lambda f: list(rows_out[0]).index(f) if f in rows_out[0] else 99)
with open(args.out_prefix + "_rows.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows_out)

mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
agg = defaultdict(lambda: defaultdict(list))
for r in rows_out:
    key = (r["method"], r["m"], r["k"])
    for f in ["recall", "mass", "touched", "gold_prec", "passage_recall", "gold_mass"]:
        if f in r:
            agg[key][f].append(r[f])
    if r["needle_true"] == r["needle_true"] and r["needle_true"] >= 0.5:      # needle heads (skip NaN)
        agg[key]["needle_hit"].append(r["needle_hit"])
        if r["distractor_hit"] == r["distractor_hit"]:
            agg[key]["distractor_hit"].append(r["distractor_hit"])

order_m = {"oracle": 0, "lexico_scan": 1, "index": 2, "index+buf": 3, "recent": 4, "sink_recent": 5}
summary = []
for (method, m, k), v in sorted(agg.items(), key=lambda x: (x[0][2], order_m[x[0][0]], x[0][1])):
    summary.append({"method": method, "m": m, "k": k, **{f: mean(v[f]) for f in v},
                    "n_needle_heads": len(v["needle_hit"])})

recon_err = {l: mean(v) for l, v in recon_all.items()}
json.dump({"summary": summary, "recon_err": recon_err, "layout": order, "layout_err": layout_err, "s": s,
           "caches": args.cache, "dict": args.dict}, open(args.out_prefix + "_summary.json", "w"), indent=2)
torch.save(post_hist, args.out_prefix + "_posting_hist.pt")

has_p = any("gold_prec" in r for r in summary)
has_d = any(r.get("distractor_hit", float("nan")) == r.get("distractor_hit", float("nan")) and "distractor_hit" in r for r in summary)
hdr = f"{'method':12s} {'m':>5s} {'k':>4s} {'recall':>7s} {'mass':>6s} {'touched':>7s} {'needle':>7s}"
hdr += f" {'distr':>6s}" if has_d else ""
hdr += f" {'goldPrec':>8s} {'psgRec':>6s} {'goldMass':>8s}" if has_p else ""
print("\n" + hdr)
for r in summary:
    line = (f"{r['method']:12s} {r['m']:5d} {r['k']:4d} {r['recall']:7.3f} {r['mass']:6.3f} "
            f"{r['touched']:7.3f} {r.get('needle_hit', float('nan')):7.3f}")
    if has_d: line += f" {r.get('distractor_hit', float('nan')):6.3f}"
    if has_p: line += f" {r['gold_prec']:8.3f} {r['passage_recall']:6.3f} {r['gold_mass']:8.3f}"
    print(line)
print(f"\nrecon err mean {mean(list(recon_err.values())):.3f} | done in {time.time()-t0:.0f}s -> {args.out_prefix}_*")
