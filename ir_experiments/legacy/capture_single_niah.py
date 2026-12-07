"""
(Legacy, superseded by capture_kv.py --task niah) Capture post-RoPE keys and queries from Llama-3.2-3B on a needle-in-a-haystack prompt.

Runs the plain HF model (no Lexico), records keys/queries right after RoPE in every layer
(the same place Lexico compresses), and saves them for offline index experiments.

Usage:
  python capture_single_niah.py --context 8192 --depth 0.5 --out $S/caches/niah_8k_d50.pt
"""
import argparse, random, torch
import transformers.models.llama.modeling_llama as ml
from transformers import AutoTokenizer, AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
p.add_argument("--context", type=int, default=8192, help="approx. prompt length in tokens")
p.add_argument("--depth", type=float, default=0.5, help="needle position, 0=start, 1=end")
p.add_argument("--n_query", type=int, default=32, help="save queries for the last N prompt positions")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()
random.seed(args.seed)

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cuda")
model.eval()

# ---------- build the prompt ----------
filler = ("The grass is green. The sky is blue. The sun is yellow. "
          "Here we go. There and back again. ")
magic = str(random.randint(1_000_000, 9_999_999))
needle = f" The special magic number is {magic}. "
question = "What is the special magic number mentioned in the text above? Answer with the number only."

n_filler_tok = len(tok(filler, add_special_tokens=False).input_ids)
reps = max(1, (args.context - 200) // n_filler_tok)
cut = int(reps * args.depth)
haystack = filler * cut + needle + filler * (reps - cut)

messages = [{"role": "user", "content": haystack + "\n\n" + question}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
enc = tok(prompt, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False)
ids = enc.input_ids.cuda()
offsets = enc.offset_mapping[0].tolist()
T = ids.shape[1]

# token positions that overlap the needle sentence (gold tokens)
c0 = prompt.index(needle); c1 = c0 + len(needle)
needle_pos = [i for i, (a, b) in enumerate(offsets) if a < c1 and b > c0 and b > a]
magic_c0 = prompt.index(magic, c0)
magic_pos = [i for i, (a, b) in enumerate(offsets) if a < magic_c0 + len(magic) and b > magic_c0 and b > a]
print(f"prompt tokens: {T}  needle tokens: {needle_pos[0]}..{needle_pos[-1]}  magic={magic}")

# ---------- hook: record q, k right after RoPE ----------
L = model.config.num_hidden_layers
K = [None] * L
Q = [None] * L
cur = {"layer": None}

def pre_hook(layer_idx):
    def f(module, a, kw):
        cur["layer"] = layer_idx
    return f

for i, layer in enumerate(model.model.layers):
    layer.self_attn.register_forward_pre_hook(pre_hook(i), with_kwargs=True)

orig_rope = ml.apply_rotary_pos_emb
def rope_and_record(q, k, cos, sin, *a, **kw):
    q2, k2 = orig_rope(q, k, cos, sin, *a, **kw)
    i = cur["layer"]
    if i is not None and K[i] is None:          # only the prefill pass
        K[i] = k2[0].detach().to("cpu", torch.float16)                     # [H_kv, T, d]
        Q[i] = q2[0, :, -args.n_query:].detach().to("cpu", torch.float16)  # [H_q, n_query, d]
    return q2, k2
ml.apply_rotary_pos_emb = rope_and_record

# ---------- run prefill + short generation (sanity check) ----------
with torch.no_grad():
    out = model.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
ml.apply_rotary_pos_emb = orig_rope
answer = tok.decode(out[0, T:], skip_special_tokens=True)
print(f"model answer: {answer!r}   correct: {magic in answer}")

assert all(k is not None for k in K), "hook did not fire in every layer"
torch.save({
    "keys": torch.stack(K),               # [L, H_kv, T, d]   post-RoPE
    "queries": torch.stack(Q),            # [L, H_q, n_query, d]  post-RoPE
    "query_pos": list(range(T - args.n_query, T)),
    "needle_pos": needle_pos,
    "magic_pos": magic_pos,
    "magic": magic,
    "answer": answer,
    "correct": magic in answer,
    "T": T, "depth": args.depth, "model": args.model,
    "num_kv_groups": model.config.num_attention_heads // model.config.num_key_value_heads,
}, args.out)
print("saved", args.out, "keys", tuple(torch.stack(K).shape))
