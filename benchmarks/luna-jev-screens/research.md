# Research contract: four Jev screens

Best-of-N picking and intact-Noul flagging failed. These four screens stay
on coarse identity judgments.

## Shared rules

Gold of the evaluation verse is absent from state. Smoke is not merged.
Language is the inferential unit. Failed calls predict false. Promising
needs a disjoint confirmation. `jev-1.13.0`. Threshold 0.5.

## Wrong language (confirmation)

**Decision:** refuse to insert a draft that is not the project language.

Disjoint verses from the first anomaly screen: MAT 10:33, ACT 20:13,
ROM 7:19, REV 9:15. Same eight Latin-script confirm languages. One Noul:
is the candidate the wrong language? Flag when that Noul is at least 0.5.

Promising if language-weighted clean accuracy ≥ 0.90 and swap TPR ≥ 0.80.

## Example gate

**Decision:** drop a retrieved example before it enters the few-shot prompt.

Frozen BoN units. Keep a real approved pair. Drop a mismatched pair and a
same-slot pair from another language.

Promising if keep accuracy ≥ 0.90 and mean drop accuracy ≥ 0.80.

## Paraphrase

**Decision:** hide a near-clone when showing 2–3 drafts.

Closest vs farthest candidate pair by chrF++ on the frozen eight-draw pool.
One Noul: are they essentially the same sentence?

Promising if closest accuracy ≥ 0.80 and farthest accuracy ≥ 0.80.

## Entity

**Decision:** flag a draft that dropped or swapped a source name.

Confirm-v1 `name_number` rows whose English token is a biblical name.
Human gold should still carry it; the swap should not.

Promising if human accuracy ≥ 0.90 and swap TPR ≥ 0.80.

## Outcome

Wrong-language confirmation passed 64/64. Example gate, name presence,
and near-clone failed their bars. See [`result.md`](result.md).
