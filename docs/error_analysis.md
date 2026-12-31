# Stage 1a error analysis (validation split, epoch-9 checkpoint)

Source: Colab error-analysis cell. 71 val chunks, 259 gold spans. Strict entity F1 per field:
ADDRESS 0.745, COMPANY 0.887, DATE 0.976, TOTAL 0.646 (overall 0.810).

## Where the errors are (validation)
| field | support | exact | missed | wrong extent | wrong field | spurious |
|---|---|---|---|---|---|---|
| ADDRESS | 73 | 51 | 6 | 16 | 0 | 1 |
| COMPANY | 62 | 55 | 4 | 2 | 1 | 5 |
| DATE | 62 | 61 | 1 | 0 | 0 | 2 |
| TOTAL | 62 | 42 | 17 | 3 | 0 | 21 |

## Case 1: TOTAL, validation receipt 15
- Gold: tagged `15.90`. Model: ... (what the model tagged, from the printout)
- Image check: [your verdict: gold right / model right / both defensible, and why]

## Case 2: ADDRESS, validation receipt 110
- Gold: three fragments ('SIMPANG OFF BATU VILLAGE. JALAN IPOH BATU', 'NO', '51200 KUALA LUMPUR MALAYSIA').
  Model: one span over the whole address.
- Image check: [your verdict]

## Pattern behind TOTAL (measured, not assumed)
- Strict TOTAL F1 0.646 -> value-level F1 0.862 on validation. Test: 0.666 -> 0.871.
- In 506 train receipts with one tagged total and a plain amount, the amount appears once in 150;
  repeated with the tag on the first occurrence in 124, on a later one in 232. No consistent position rule.

## What I did not check
- Only the first 8 errors per field were printed; the pattern is from those, not all errors.
- One seed, one run; validation differences under about 0.01 are not resolvable.