import json, os
from pathlib import Path

v3_l3 = json.loads(Path("benchmark-data/gold-corruption-v3/l0003-by-language.json").read_text())["by_language"]
v1_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-v1/data/languages.json").read_text())["languages"]}
confirm_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-confirm-v1/data/languages.json").read_text())["languages"]}

def show(name, subset):
    merged = {}
    for code in subset:
        if code not in v3_l3:
            continue
        row = v3_l3[code]
        for k, acc in row["accuracy_by_break_type"].items():
            n = row["n_by_break_type"][k]
            h = merged.setdefault(k, [0.0, 0])
            h[0] += acc * n
            h[1] += n
    bt = {k: v[0] / v[1] for k, v in merged.items()}
    fit6 = sum(bt.values()) / len(bt)
    fit50 = 0.5 * (bt["human"] + sum(v for k, v in bt.items() if k != "human") / 5.0)
    print(f"{name:12s} | 6-pile={fit6:.4f} | 50/50={fit50:.4f} | "
          f"human={bt['human']:.3f} wrong={bt['wrong_verse']:.3f} omit={bt['omit']:.3f} "
          f"graft={bt['neighbor_graft']:.3f} name={bt['name_number']:.3f} typo={bt['char_edit']:.3f}")

print(f"CPU cores: {os.cpu_count()}")
print("=== l0003.py baseline on gold-corruption-v3 ===")
show("ALL (37)", v3_l3.keys())
show("V1-18", v1_langs)
show("CONFIRM-19", confirm_langs)

print("\n=== low-resource-traces-v1 inspection ===")
for code in ["aii", "sus", "gun"]:
    p = Path(f"benchmark-data/low-resource-traces-v1/data/traces/{code}.jsonl")
    lines = p.read_text().splitlines()
    r = json.loads(lines[0])
    gens = r.get("generations", {})
    g0 = next(iter(gens.values())) if gens else {}
    print(f"{code}: {len(lines)} rows | keys={list(r.keys())} | keep_keys={list(gens.keys())} | gen0_keys={list(g0.keys()) if isinstance(g0, dict) else g0}")
