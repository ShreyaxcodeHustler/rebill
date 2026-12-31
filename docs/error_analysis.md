# Stage 1a error analysis (validation split, epoch-9 checkpoint)

Source: Colab error-analysis cell on the 71 validation chunks (62 receipts), 259 gold spans.
Strict entity-level F1 (seqeval, per chunk): ADDRESS 0.745, COMPANY 0.887, DATE 0.976, TOTAL 0.646, overall 0.810.
Receipt numbers below are indices into the full train split (`ds[n]`). Verdicts are from looking at the receipt images.

## Where the errors are (validation)

| field | support | exact | missed | wrong extent | wrong field | spurious |
|---|---|---|---|---|---|---|
| ADDRESS | 73 | 51 | 6 | 16 | 0 | 1 |
| COMPANY | 62 | 55 | 4 | 2 | 1 | 5 |
| DATE | 62 | 61 | 1 | 0 | 0 | 2 |
| TOTAL | 62 | 42 | 17 | 3 | 0 | 21 |

TOTAL and ADDRESS account for 42 of the 50 failed gold spans (TOTAL 20, ADDRESS 22).

## Case 1: TOTAL, receipt 15 (label position ambiguity)

- Gold tags one occurrence of `15.90`. The model predicted `15.90` at a different position, so strict matching counts one missed span and one spurious span for the same amount.
- Image check: `15.90` appears several times on the receipt.
- Verdict: both defensible. The amount is repeated, and strict matching penalises the model for choosing a different occurrence than the gold. Receipt 12 is the same receipt (confirmed duplicate); there the model predicted no TOTAL at all.

## Case 2: ADDRESS, receipt 110 (fragmented gold label)

- Gold has three separate pieces: `SIMPANG OFF BATU VILLAGE. JALAN IPOH BATU`, `NO`, `51200 KUALA LUMPUR MALAYSIA`.
- Model predicted one span: `NO 7. SIMPANG OFF BATU VILLAGE. JALAN IPOH BATU 5. 51200 KUALA LUMPUR MALAYSIA`.
- Image check: the gold text matches the address printed on the bill. The two numerals `7.` and `5.` are the words the gold leaves untagged (derived from the printed spans, since the model's span is contiguous), and that is what splits the gold into three pieces.
- Verdict: the gold text is right but its spans are fragmented; the model's single contiguous span is defensible. Strict F1 counts this as 3 wrong-extent errors.

## Case 3: COMPANY, receipt 322 (two valid names)

- Gold tags `FAMILYMART`; the model predicted `MAXINCOME RESOURCES SDN BHD`.
- Image check: `MAXINCOME RESOURCES SDN BHD` is also a correct company name on the bill.
- Verdict: both defensible. The receipt carries both a brand name and a legal company name, and the gold picks one.

## Patterns behind the errors (measured, not assumed)

- **TOTAL is mostly a position problem.** Scoring by value instead of position lifts TOTAL F1 from 0.646 to 0.862 (validation) and from 0.666 to 0.871 (test). The value-level score is lenient and position-free, so it is a secondary diagnostic. Strict F1 stays the primary metric.
- **The gold has no consistent position rule for repeated totals.** In 506 train receipts with exactly one TOTAL-tagged word and a plain amount: the amount appears once in 150; repeated with the tag on the first occurrence in 124; repeated with the tag on a later occurrence in 232.
- **ADDRESS errors are mostly extent.** 16 of 22 failures. In the printed cases (receipts 20, 23, 77) the model's span starts earlier than the gold and includes the house number (`75,`, `53,`, `NO. 1`). The gold includes the house number in some receipts (receipt 0: `NO.53 ...`) and not in others, so the label is inconsistent. Not every case has been checked against its image.
- **COMPANY errors in the printed cases** look like label or ambiguity problems more than model failures (receipts 183, 301, 314, 322), with two clear model errors (receipt 77 includes `DIMILIKI:`; receipt 152 drops `WATSONS`).
- **Model error that is not a label issue:** DATE receipt 314, where the model tagged `20180428/191204` as a date.

## What this does not show

- Only the first 8 errors per field were printed; the patterns above come from those, not from all errors.
- Images were checked for 3 validation receipts only.
- One seed, one run. Validation differences under about 0.01 are not resolvable with 259 entities.
- Train and test share merchants (53 near-duplicate pairs by word overlap), so scores partly reflect recognising merchants seen in training.
- Scores are per chunk, so an entity cut at a chunk boundary counts as two partial entities.

## Decision

No retraining. The errors point mainly at label ambiguity (repeated amounts, inconsistent address extents, two valid company names), not at a model change I can name. Test was scored once with the epoch-9 checkpoint: strict F1 0.824 overall (ADDRESS 0.765, COMPANY 0.932, DATE 0.957, TOTAL 0.666).