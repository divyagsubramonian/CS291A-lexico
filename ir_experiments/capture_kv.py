"""
Capture post-RoPE keys/queries for several retrieval tasks (one model load, many prompts).

Tasks
  niah     : single needle in repeated filler, sweep context x depth (same as capture_single_niah.py)
  multikey : N lookalike needles ("magic number for <word>") in real WikiText, ask about one
  hotpot   : HotpotQA distractor setting, 10 passages (2 gold + 8 distractors) + question

Usage
  python capture_kv.py --task niah --contexts 4096,8192,16384 --depths 0.1,0.5,0.9 --out_dir $S/caches/niah
  python capture_kv.py --task multikey --contexts 8192 --n_examples 3 --out_dir $S/caches/multikey
  python capture_kv.py --task hotpot --n_examples 30 --out_dir $S/caches/hotpot
"""
import argparse, os, random, re, string, torch
import transformers.models.llama.modeling_llama as ml
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset

p = argparse.ArgumentParser()
p.add_argument("--task", required=True, choices=["niah", "multikey", "hotpot"])
p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
p.add_argument("--contexts", default="8192")
p.add_argument("--depths", default="0.5")
p.add_argument("--n_examples", type=int, default=3)
p.add_argument("--n_keys", type=int, default=6)
p.add_argument("--n_query", type=int, default=32)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out_dir", required=True)
args = p.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
rng = random.Random(args.seed)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cuda").eval()
L = model.config.num_hidden_layers
G = model.config.num_attention_heads // model.config.num_key_value_heads

# ---------------- hooks: record q, k right after RoPE (prefill only) ----------------
state = {"layer": None, "K": None, "Q": None}
for i, layer in enumerate(model.model.layers):
    layer.self_attn.register_forward_pre_hook(lambda m, a, kw, i=i: state.__setitem__("layer", i), with_kwargs=True)
orig_rope = ml.apply_rotary_pos_emb
def rope_and_record(q, k, cos, sin, *a, **kw):
    q2, k2 = orig_rope(q, k, cos, sin, *a, **kw)
    i = state["layer"]
    if state["K"] is not None and state["K"][i] is None:
        state["K"][i] = k2[0].detach().to("cpu", torch.float16)
        state["Q"][i] = q2[0, :, -args.n_query:].detach().to("cpu", torch.float16)
    return q2, k2
ml.apply_rotary_pos_emb = rope_and_record


def tokens_of(offsets, c0, c1):
    return [i for i, (a, b) in enumerate(offsets) if b > a and a < c1 and b > c0]


def run(user_text, spans, check, max_new, out_path, meta):
    """spans: list of (name, substring) located in order inside the final prompt."""
    prompt = tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc.offset_mapping[0].tolist()
    T = enc.input_ids.shape[1]
    located, cursor = {}, 0
    for name, sub in spans:
        c0 = prompt.index(sub, cursor)
        located.setdefault(name, []).append(tokens_of(offsets, c0, c0 + len(sub)))
        # containers (needle, passage) and sentences: next search starts inside them; numbers: after them
        cursor = c0 if name in ("needle", "passage", "sent") else c0 + len(sub)
    state["K"], state["Q"] = [None] * L, [None] * L
    with torch.no_grad():
        out = model.generate(enc.input_ids.cuda(), attention_mask=torch.ones_like(enc.input_ids).cuda(),
                             max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
    answer = tok.decode(out[0, T:], skip_special_tokens=True)
    K, Q = state["K"], state["Q"]
    state["K"] = None
    assert all(k is not None for k in K), "hook did not fire in every layer"
    rec = {"keys": torch.stack(K), "queries": torch.stack(Q),
           "query_pos": list(range(T - args.n_query, T)), "T": T, "num_kv_groups": G,
           "answer": answer, "correct": check(answer), "model": args.model, **meta}
    rec.update(build_fields(located))
    torch.save(rec, out_path)
    print(f"{os.path.basename(out_path)}: T={T} correct={rec['correct']} answer={answer.strip()[:60]!r}")


def build_fields(located):
    f = {}
    if "magic" in located:
        f["magic_pos"] = located["magic"][0]
    if "distractor" in located:
        f["distractor_pos"] = sorted(t for lst in located["distractor"] for t in lst)
    if "passage" in located:
        f["passages"] = [{"start": min(t), "end": max(t) + 1, "gold": g}
                         for t, g in zip(located["passage"], build_fields.gold_flags)]
        gold_sent = sorted(t for lst in located.get("sent", []) for t in lst)
        f["magic_pos"] = gold_sent                     # gold tokens = supporting-fact sentences
    return f
build_fields.gold_flags = []


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(w for w in s.split() if w not in {"a", "an", "the"})


# ---------------- tasks ----------------
if args.task == "niah":
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    n_fill = len(tok(filler, add_special_tokens=False).input_ids)
    q = "What is the special magic number mentioned in the text above? Answer with the number only."
    for ctx in map(int, args.contexts.split(",")):
        for depth in map(float, args.depths.split(",")):
            magic = str(rng.randint(1_000_000, 9_999_999))
            needle = f" The special magic number is {magic}. "
            reps = max(1, (ctx - 200) // n_fill); cut = int(reps * depth)
            text = filler * cut + needle + filler * (reps - cut) + "\n\n" + q
            run(text, [("needle", needle), ("magic", magic)], lambda a, m=magic: m in a, 16,
                f"{args.out_dir}/niah_{ctx//1024}k_d{int(depth*100)}.pt",
                {"task": "niah", "context": ctx, "depth": depth, "magic": magic})

elif args.task == "multikey":
    wt = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    W = " ".join(t.strip() for t in wt["text"] if len(t.strip()) > 50 and not t.strip().startswith("="))
    words = ["apple", "river", "candle", "violet", "harbor", "pepper", "meadow", "copper", "falcon", "lantern"]
    for ctx in map(int, args.contexts.split(",")):
        for ex in range(args.n_examples):
            start = rng.randint(0, len(W) - ctx * 6)
            ids = tok(W[start: start + ctx * 6], add_special_tokens=False).input_ids[: ctx - 400]
            hay = tok.decode(ids)
            hay = hay[hay.find(". ") + 2:]                                  # start at a sentence boundary
            keys = rng.sample(words, args.n_keys)
            nums = [str(rng.randint(1_000_000, 9_999_999)) for _ in keys]
            target = rng.randrange(args.n_keys)
            depths = sorted(rng.uniform(0.05, 0.95) for _ in keys)
            pieces, prev, spans = [], 0, []
            for kw, num, d in zip(keys, nums, depths):
                cut = hay.find(". ", int(d * len(hay)))
                cut = len(hay) if cut < 0 else cut + 2
                needle = f"The special magic number for {kw} is {num}. "
                pieces += [hay[prev:cut], needle]; prev = cut
                spans.append(("magic" if kw == keys[target] else "distractor", num))
            text = "".join(pieces) + hay[prev:]
            text += f"\n\nWhat is the special magic number for {keys[target]} mentioned in the text above? Answer with the number only."
            run(text, spans, lambda a, m=nums[target]: m in a, 16,
                f"{args.out_dir}/multikey_{ctx//1024}k_ex{ex}.pt",
                {"task": "multikey", "context": ctx, "depth": depths[target], "magic": nums[target],
                 "n_keys": args.n_keys})

elif args.task == "hotpot":
    try:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    except Exception:
        ds = load_dataset("hotpot_qa", "distractor", split="validation", trust_remote_code=True)
    for ex in range(args.n_examples):
        e = ds[ex]
        titles, sents = e["context"]["title"], e["context"]["sentences"]
        sup = set(zip(e["supporting_facts"]["title"], e["supporting_facts"]["sent_id"]))
        gold_titles = {t for t, _ in sup}
        parts, spans, gold_flags = [], [], []
        for i, (t, ss) in enumerate(zip(titles, sents)):
            body = "".join(ss).strip()
            parts.append(f"Passage {i+1} (Title: {t}): {body}")
            spans.append(("passage", body)); gold_flags.append(t in gold_titles)
            for j, s_ in enumerate(ss):
                if (t, j) in sup and s_.strip():
                    spans.append(("sent", s_.strip()))
        text = ("Answer the question using the passages below.\n\n" + "\n\n".join(parts) +
                f"\n\nQuestion: {e['question']}\nAnswer with a short phrase only.")
        build_fields.gold_flags = gold_flags
        gold = norm(e["answer"])
        run(text, spans, lambda a, g=gold: g in norm(a), 32, f"{args.out_dir}/hotpot_ex{ex:02d}.pt",
            {"task": "hotpot", "question": e["question"], "gold_answer": e["answer"], "context": 0, "depth": -1})

ml.apply_rotary_pos_emb = orig_rope
print("done")
