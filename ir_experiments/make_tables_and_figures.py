"""
Rebuild every table (Markdown) and figure (PNG + PDF) in the report from the saved result files.

  python make_tables_and_figures.py \
      --gsm8k results/gsm8k_results.csv \
      --retrieval $S/ir_results/retrieval \
      --reuse $S/ir_results/reuse \
      --out results/

Inputs are the *_summary.json files written by eval_atom_index.py and eval_cross_layer_reuse.py,
plus the hand-collected GSM8K table (lm_eval scores).
"""
import argparse, csv, glob, json, os, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument("--gsm8k", default="results/gsm8k_results.csv")
p.add_argument("--retrieval", required=True)
p.add_argument("--reuse", required=True)
p.add_argument("--out", default="results")
args = p.parse_args()
os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
os.makedirs(os.path.join(args.out, "summaries"), exist_ok=True)

# validated categorical palette (fixed order) + markers so identity never relies on color alone
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MK = ["o", "s", "^", "D"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "lines.linewidth": 2,
                     "lines.markersize": 7, "legend.frameon": False, "savefig.dpi": 200})
nan = float("nan")
md = []


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, "figures", f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def table(title, header, rows, note=None):
    md.append(f"\n### {title}\n")
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        md.append("| " + " | ".join(r) + " |")
    if note:
        md.append(f"\n*{note}*")


f2 = lambda x: "–" if x != x else f"{x:.2f}"
f3 = lambda x: "–" if x != x else f"{x:.3f}"
pct = lambda x: "–" if x != x else f"{100*x:.1f}%"


def load_retrieval(name, s):
    f = os.path.join(args.retrieval, f"{name}_s{s}_summary.json")
    if not os.path.exists(f):
        return None
    shutil.copy(f, os.path.join(args.out, "summaries"))
    return {(x["method"], x["m"], x["k"]): x for x in json.load(open(f))["summary"]}


def load_reuse(name):
    f = os.path.join(args.reuse, f"{name}_summary.json")
    if not os.path.exists(f):
        return None, None
    shutil.copy(f, os.path.join(args.out, "summaries"))
    j = json.load(open(f))
    return {(x["source"], x["r"], x["k"]): x for x in j["summary"]}, j["adjacent_overlap"]


g = lambda S, meth, m, k, key: (S or {}).get((meth, m, k), {}).get(key, nan)

# ---------------- Table 1 / Figure 1: GSM8K ----------------
rows = list(csv.DictReader(open(args.gsm8k)))
fl = lambda r, k: float(r[k]) if r[k] else nan
table("Table 1. KV-cache compression vs. GSM8K accuracy (Llama-3.2-3B-Instruct, 200 q, 5-shot)",
      ["Method", "Dict. trained at", "s", "Bytes/vector", "Memory", "Recon. err", "Flexible", "Strict"],
      [[r["setting"].replace("_", " "), r["dictionary_trained_at"] or "–", r["sparsity"] or "–", r["bytes_per_vector"],
        f"{float(r['memory_pct']):.1f}%", f2(fl(r, "recon_err")), f"{fl(r,'flexible'):.3f}", f"{fl(r,'strict'):.3f}"]
       for r in rows], "stderr ≈ ±0.034; bytes/vector = 3s+2 (Lexico) vs 128×2 (fp16).")

fig, ax = plt.subplots(figsize=(5.2, 3.4))
full = [r for r in rows if r["setting"] == "full_cache"][0]
ax.axhline(fl(full, "flexible"), color=INK2, ls="--", lw=1.2)
ax.text(8.4, fl(full, "flexible") + 0.012, "full cache", color=INK2, fontsize=9, ha="left")
for i, dict_s in enumerate(["8", "24"]):
    pts = sorted([r for r in rows if r["dictionary_trained_at"] == dict_s], key=lambda r: float(r["memory_pct"]))
    x = [float(r["memory_pct"]) + 0.35 * i for r in pts]; y = [fl(r, "flexible") for r in pts]  # small x-offset so overlapping points stay visible
    e = [1.96 * fl(r, "flexible_stderr") for r in pts]
    ax.errorbar(x, y, yerr=e, color=C[i], marker=MK[i], capsize=3, label=f"dictionary trained at s={dict_s}")
    for r, xx, yy in zip(pts, x, y):
        ax.annotate(f"s={r['sparsity']}", (xx, yy), textcoords="offset points", xytext=(6, -20) if i else (-30, 6),
                    fontsize=8, color=INK)
ax.set_xlabel("KV-cache memory vs. full (%)"); ax.set_ylabel("GSM8K accuracy (flexible)")
ax.set_xlim(8, 31); ax.set_ylim(0.3, 0.8); ax.legend(loc="lower right", fontsize=8)
save(fig, "fig1_gsm8k_vs_memory")

# ---------------- Table 2 / Figure 2: needle found vs index work (8K, depth 50%) ----------------
ms = [16, 64, 256, 1024]
R8 = {s: load_retrieval("niah_8k_d50", s) for s in (8, 16, 24)}
if R8[16]:
    trs = [["Index", str(m), pct(g(R8[16], "index", m, 128, "touched")), f2(g(R8[16], "index", m, 128, "needle_hit"))] for m in ms]
    trs += [["Lexico full scan", "4096", "100%", f2(g(R8[16], "lexico_scan", 4096, 128, "needle_hit"))],
            ["Sink + recent", "–", "0%", f2(g(R8[16], "sink_recent", 0, 128, "needle_hit"))]]
    table("Table 2. Needle found vs. share of the index searched (single needle, 8K, depth 50%, s=16, k=128)",
          ["Method", "Atoms walked m", "Index searched", "Needle found"], trs)
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for i, s in enumerate((8, 16, 24)):
    S = R8[s]
    if not S: continue
    x = [100 * g(S, "index", m, 128, "touched") for m in ms] + [100]
    y = [g(S, "index", m, 128, "needle_hit") for m in ms] + [g(S, "lexico_scan", 4096, 128, "needle_hit")]
    ax.plot(x, y, color=C[i], marker=MK[i], label=f"s={s}")
    ax.annotate(f"s={s}", (x[-1], y[-1]), textcoords="offset points", xytext=(6, -3), fontsize=8, color=INK)
ax.plot([0], [0], marker="x", color=INK2, ls="none", label="sink + recent window")
ax.set_xscale("symlog", linthresh=5); ax.set_xticks([0, 5, 10, 30, 100]); ax.set_xticklabels(["0", "5", "10", "30", "100"])
ax.set_xlabel("Share of the index searched (%)"); ax.set_ylabel("Needle found (k=128)")
ax.set_ylim(-0.03, 1.03); ax.legend(loc="lower right", fontsize=8)
save(fig, "fig2_needle_vs_work")

# ---------------- Table 3 / Figure 3: needle vs context length ----------------
lens, depths = [4, 8, 16], [10, 50, 90]
combos = [(24, 1024), (16, 1024), (24, 256), (16, 256)]
def avg_needle(s, m, L):
    v = [g(load_retrieval(f"niah_{L}k_d{d}", s), "index", m, 128, "needle_hit") for d in depths]
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else nan
def avg_touched(s, m):
    return g(load_retrieval("niah_8k_d50", s), "index", m, 128, "touched")
grid = {c: [avg_needle(c[0], c[1], L) for L in lens] for c in combos}
table("Table 3. Needle found vs. context length (k=128, mean over depths 10/50/90%)",
      ["Method", "s", "Index searched (8K)", "4K", "8K", "16K"],
      [[f"Index, m={m}", str(s), pct(avg_touched(s, m)), *[f2(v) for v in grid[(s, m)]]] for s, m in combos] +
      [["Sink + recent", "–", "0%", *[f2(g(load_retrieval(f"niah_{L}k_d50", 16), "sink_recent", 0, 128, "needle_hit")) for L in lens]]])
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for i, (s, m) in enumerate(combos):
    ax.plot(lens, grid[(s, m)], color=C[i], marker=MK[i], label=f"s={s}, m={m}")
ax.set_xscale("log", base=2); ax.set_xticks(lens); ax.set_xticklabels(["4K", "8K", "16K"])
ax.set_xlabel("Context length (tokens)"); ax.set_ylabel("Needle found (k=128)")
ax.set_ylim(0, 1.0); ax.legend(loc="lower left", fontsize=8, ncol=2)
save(fig, "fig3_needle_vs_length")

# ---------------- Table 4: depth ----------------
table("Table 4. Needle found by depth (s=24, m=1024, k=128)", ["Context", "Depth 10%", "Depth 50%", "Depth 90%"],
      [[f"{L}K", *[f2(g(load_retrieval(f"niah_{L}k_d{d}", 24), "index", 1024, 128, "needle_hit")) for d in depths]] for L in lens])

# ---------------- Table 5: multi-key ----------------
MKY = load_retrieval("multikey_8k", 16)
if MKY:
    def mrow(name, meth, m):
        n, d = g(MKY, meth, m, 128, "needle_hit"), g(MKY, meth, m, 128, "distractor_hit")
        t = g(MKY, meth, m, 128, "touched")
        return [name, "–" if meth == "oracle" else pct(t), f2(n), f2(d), "–" if not d else f"{n/d:.1f}×"]
    table("Table 5. Multi-key needles with lookalikes (8K WikiText, 6 keys, 3 prompts, s=16, k=128)",
          ["Method", "Index searched", "Target found", "Lookalike found", "Target ÷ lookalike"],
          [mrow("Full attention (oracle)", "oracle", 0), mrow("Lexico full scan", "lexico_scan", 4096),
           mrow("Index, m=1024", "index", 1024), mrow("Index, m=256", "index", 256), mrow("Sink + recent", "sink_recent", 0)])

# ---------------- Table 6: HotpotQA ----------------
HP = load_retrieval("hotpot", 16)
if HP:
    ref = g(HP, "oracle", 0, 32, "gold_mass")
    hrow = lambda name, meth, m: [name, "–" if meth == "oracle" else pct(g(HP, meth, m, 32, "touched")),
                                  f3(g(HP, meth, m, 32, "gold_mass")), pct(g(HP, meth, m, 32, "gold_mass") / ref)]
    table("Table 6. HotpotQA distractor setting (30 questions, 10 passages, s=16, k=32)",
          ["Method", "Index searched", "Attention on gold passages", "% of full attention's"],
          [hrow("Full attention (oracle top-k)", "oracle", 0), hrow("Lexico full scan", "lexico_scan", 4096),
           hrow("Index, m=256", "index", 256), hrow("Index, m=1024", "index", 1024),
           hrow("Index + 128-token buffer, m=256", "index+buf", 256), hrow("Index + 128-token buffer, m=1024", "index+buf", 1024),
           hrow("Sink + recent", "sink_recent", 0)],
          "Measured at the last prompt token, where full attention gives gold passages only ~2% of its weight.")

# ---------------- Table 7 / Figures 4-5: cross-layer reuse ----------------
tests = [("niah_8k_s16", "Needle 8K", "needle"), ("niah_16k_s16", "Needle 16K", "needle"),
         ("multikey_s16", "Lookalikes 8K", "needle"), ("hotpot_s16", "HotpotQA", "gold_rec")]
reuse = {t: load_reuse(t) for t, _, _ in tests}
trs = []
for t, label, key in tests:
    S, _ = reuse[t]
    if not S: continue
    for src, sname in [("exact", "Exact"), ("index_m1024", "Index m=1024"), ("index_m256", "Index m=256")]:
        trs.append([label, sname, *[f"{f2(S.get((src, r, 128), {}).get('mid_cov', nan))} / "
                                    f"{f2(S.get((src, r, 128), {}).get(key, nan))}" for r in (1, 2, 4)]])
    trs.append([label, "Random", f"{f2(S.get(('random', 1, 128), {}).get('mid_cov', nan))} / "
                                 f"{f2(S.get(('random', 1, 128), {}).get(key, nan))}", "", ""])
if trs:
    table("Table 7. Cross-layer reuse (s=16, k=128, one shared selection per layer, middle tokens only). "
          "Cells: middle-attention coverage / needle found (HotpotQA: gold recovered)",
          ["Test", "Selection", "Every layer (r=1)", "Every 2nd (r=2, 50% saved)", "Every 4th (r=4, 75% saved)"], trs)

fig, ax = plt.subplots(figsize=(6.2, 3.4))
for i, (t, label, _) in enumerate(tests):
    _, adj = reuse[t]
    if not adj: continue
    a = adj["128"] if "128" in adj else adj[128]
    ax.plot(range(len(a)), a, color=C[i], marker=MK[i], markersize=4, lw=1.6, label=label)
ax.set_xlabel("Layer l (overlap between layer l and l+1)"); ax.set_ylabel("Shared top-128 tokens")
ax.set_ylim(0, 1); ax.legend(loc="lower right", fontsize=8, ncol=2)
save(fig, "fig4_adjacent_layer_overlap")

fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.9), sharey=True)
for ax, (t, label, _) in zip(axes, tests):
    S, _ = reuse[t]
    if not S: continue
    for i, (src, sname) in enumerate([("exact", "exact"), ("index_m1024", "index m=1024"), ("index_m256", "index m=256")]):
        ax.plot([0, 50, 75], [S.get((src, r, 128), {}).get("mid_cov", nan) for r in (1, 2, 4)],
                color=C[i], marker=MK[i], label=sname)
    ax.set_title(label, fontsize=10, color=INK); ax.set_xticks([0, 50, 75]); ax.set_xlabel("Searches saved (%)")
axes[0].set_ylabel("Middle-attention coverage"); axes[0].set_ylim(0, 0.7)
axes[-1].legend(loc="lower left", fontsize=8)
save(fig, "fig5_reuse_coverage")

open(os.path.join(args.out, "tables.md"), "w").write("# Results tables\n" + "\n".join(md) + "\n")
print(f"wrote {args.out}/tables.md, {args.out}/figures/*.png|pdf, {args.out}/summaries/*.json")
