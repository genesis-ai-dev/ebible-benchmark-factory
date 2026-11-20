# Jev screens v1

Four frozen gold-blind slices. Do not regenerate.

| File | Units | Label |
|---|---:|---|
| `data/wrong_language.jsonl` | 64 | same-script language swap, new verses |
| `data/example_gate.jsonl` | 120 | keep / mismatch / wrong-language example |
| `data/paraphrase.jsonl` | 80 | closest vs farthest 8-draw pair |
| `data/entity.jsonl` | 64 | biblical name present vs swapped |

```bash
uv run python3 benchmark-data/jev-screens-v1/freeze.py
```
