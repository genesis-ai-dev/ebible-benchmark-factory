# Research contract: Luna reasoning effort

Every tested prompt-context aid has failed fresh confirmation, including the
final moderate-expansion PEV gate. One materially different mechanism remains:
allow Luna a small hidden reasoning budget while leaving the actual translation
prompt byte-identical. This tests model deliberation, not additional examples,
target hints, source context, or a post-hoc selector.

Fifteen new outcome-blind Gata' verses are sampled three per New Testament
genre stratum. They exclude the 600 approved examples, all 473 prior or
historical evaluation indices, and normalized source duplicates. Selection
uses only source metadata and target availability.

Both arms use exact `openai/gpt-5.6-luna`, temperature omitted, the same 20
approved Gata' examples, and the same 768-token ceiling. `reasoning_none`
explicitly disables reasoning. `reasoning_low` sends OpenRouter's supported
`{"effort": "low"}` control. The audit requires identical prompt hashes and
records reported reasoning tokens, completion tokens, provider, exact model,
and cost.

Low reasoning is promising only if it gains at least +1.0 mean chrF++, improves
at least 10/15 units, does not worsen mean TER, at least 12 treatment calls
report reasoning tokens, does not increase foreign-script outputs, and manual
review finds no major semantic regression. This is a single-language screen;
any pass needs larger fresh multilingual confirmation. Thirty calls are
expected to cost $0.14, with a $0.30 stop-and-review ceiling.
