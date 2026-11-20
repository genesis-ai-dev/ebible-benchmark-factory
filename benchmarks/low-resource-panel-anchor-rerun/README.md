# Anchor re-run on the fixed reasoning budget

Re-runs the 16 zero- and three-example anchor prompts (8 languages x k=0,3)
for Opus 5.5, GPT-6.1 Sol, Kimi K3 and Haiku 5.5, whose stored anchors were
truncated when low-effort reasoning shared the frozen 256/768 answer cap.
Prompts are rebuilt from the parent run and hash-checked; the only change is
2048 tokens of reasoning headroom and truncation-before-empty labelling.
