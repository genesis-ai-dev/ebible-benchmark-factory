# Claude Fable 5.1 low-resource extension

Adds exactly `anthropic/claude-fable-5.1` (catalog slug
`anthropic/claude-fable-5.1-20260831`, $10/M input, $50/M output) to the frozen
eight-language panel, reusing the parent run's 40 prompts. Reasoning is
mandatory, so it runs at `low` like stored Fable 5. It is the first panel model
run on the fixed harness: reasoning gets 2048 tokens of headroom above the
frozen 256/768 answer caps, so reasoning cannot starve the answer.

```bash
python -m ebiblebench.cli validate benchmarks/low-resource-panel-fable51
python -m ebiblebench.cli run benchmarks/low-resource-panel-fable51 --smoke 3 --yes
python -m ebiblebench.cli run benchmarks/low-resource-panel-fable51 --yes
```
