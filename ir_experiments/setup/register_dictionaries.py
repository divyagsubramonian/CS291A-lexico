"""
Register trained dictionaries in lexico/path_to_dictionary.json so LlamaForCausalLMLexico can find them.

Lexico looks dictionaries up by "<model>_N_<size>_s_<sparsity>". A dictionary trained at one sparsity
can be used at another by adding an alias (we evaluate s=12 and s=16 with the s=8 dictionary, and
s=16 with the s=24 dictionary).

  python register_dictionaries.py                       # register every .pt in dictionaries/ + default aliases
  python register_dictionaries.py --alias 16=24         # point s=16 at the s=24 dictionary
  python register_dictionaries.py --alias 16=8 12=8     # back to the defaults

The JSON then contains absolute, machine-specific paths
"""
import argparse, glob, json, os

p = argparse.ArgumentParser()
p.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
p.add_argument("--N", type=int, default=4096)
p.add_argument("--alias", nargs="*", default=None, help="TARGET=SOURCE sparsities, e.g. 16=24")
p.add_argument("--quiet", action="store_true")
args = p.parse_args()

repo = os.environ.get("REPO") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
jp = os.path.join(repo, "lexico", "path_to_dictionary.json")
ddir = os.path.join(repo, "lexico", "dictionary_learning", "dictionaries")
d = json.load(open(jp))

for f in sorted(glob.glob(os.path.join(ddir, "*.pt"))):      # e.g. meta-llama_Llama-3.2-3B-Instruct_N_4096_s_8.pt
    d[os.path.basename(f)[:-3].replace("_", "/", 1)] = f

key = lambda s: f"{args.model}_N_{args.N}_s_{s}"
aliases = args.alias if args.alias is not None else ["12=8", "16=8"]
explicit = args.alias is not None
for a in aliases:
    tgt, src = a.split("=")
    if key(src) not in d:
        continue
    if explicit or key(tgt) not in d:    # defaults never overwrite a deliberate alias
        d[key(tgt)] = d[key(src)]

json.dump(d, open(jp, "w"), indent=4)
if not args.quiet:
    for k, v in d.items():
        if args.model in k:
            print(f"{k} -> {os.path.basename(v)}")
