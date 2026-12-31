# SROIE data notes

Written: 2026-12-13. Source notebook: `notebooks/00_explore_sroie.ipynb`.
Every number below comes from my own run in that notebook unless marked HYPOTHESIS.

## 1. Dataset

- Hugging Face id: `mp-02/sroie`
- Splits: train = 626 receipts, test = 347 receipts (973 total)
- Columns: `image` (PIL image), `words` (list of str), `ner_tags` (list of ClassLabel ids), `bboxes` (list of [x0, y0, x1, y1])
- No validation split exists. I must carve one (10%) out of train and use test only once at the end.

## 2. Tag mapping (verified from `features["ner_tags"].feature.names`)

| id | name |
|---|---|
| 0 | S-COMPANY |
| 1 | S-DATE |
| 2 | S-ADDRESS |
| 3 | S-TOTAL |
| 4 | O |

Important: `O` is id 4, not 0. Tags are per-word `S-` tags with no B/I boundary information.
Consequence: never hardcode the names list. Read it from `ds["train"].features["ner_tags"].feature.names`.
`labels.to_bio` takes the names list as an argument, so it works with this order. Test added: `test_real_sroie_order`.

## 3. Bounding boxes

- Scale: normalised 0-1000, not pixels.
- Evidence: over the first 10 train receipts, max_x was 653-956 and max_y was 809-991, while image width was 180-392 px and height 512 px. Pixel boxes cannot exceed the image size. The ratio max_x / W varied from 1.8 to 4.87.
- Confirmation: I drew the boxes on receipt 0 after scaling by W/1000 and H/1000. They sit on the matching words across the whole receipt.
- Consequence: feed boxes to LayoutLMv3 as they are. `normalize_boxes` only needs to clamp values to 0-1000, no rescaling. Test: a box already in range comes out unchanged.
- Not yet checked: whether any box in the full dataset falls outside 0-1000 or has x1 < x0.

## 4. Images

- In the 10 receipts checked, height was always 512 and width varied (180-392).
- HYPOTHESIS: images were resized to a fixed height with the aspect ratio kept. Not verified against the dataset documentation.

## 5. Receipt length (words per receipt)

| split | n | min | median | max | p90 | over 150 words |
|---|---|---|---|---|---|---|
| train | 626 | 27 | 109 | 240 | 168 | 95 (15.2%) |
| test | 347 | 54 | 108 | 211 | 167 | 59 (17.0%) |

- Train and test have similar length distributions.
- About 1 in 6 receipts exceeds 150 words, so chunking triggers often. No receipt exceeds 240 words, so at most 2 chunks of 150 are needed.
- Initial measurement: in the first 100 train receipts, 150-word chunking produced 112 chunks with mean 247 tokens, max 419 tokens, and 0 chunks over 512.
- Full-dataset measurement: train has 721 chunks with mean 252.61303744798892 tokens, max 440 tokens, and 0 chunks over 512; test has 406 chunks with mean 246.60591133004925 tokens, max 436 tokens, and 0 chunks over 512.

## 6. Tag frequency (train, word level)

| tag | words | share |
|---|---|---|
| O | 61,423 | 84.9% |
| S-ADDRESS | 6,906 | 9.5% |
| S-COMPANY | 2,689 | 3.7% |
| S-DATE | 730 | 1.0% |
| S-TOTAL | 642 | 0.9% |

- Total words: 72,390.
- About 85% of words are `O`, so token accuracy is meaningless (always predicting O scores about 85%). Use entity-level F1.
- Rarest by word count: TOTAL, then DATE. Both are short spans, so one wrong word is a whole wrong entity.

## 7. Receipts with no tag for a field (train, of 626)

| field | receipts missing | share |
|---|---|---|
| S-COMPANY | 11 | 1.8% |
| S-DATE | 6 | 1.0% |
| S-ADDRESS | 5 | 0.8% |
| S-TOTAL | 2 | 0.3% |

This check only finds absent labels. It cannot find labels on the wrong words (see section 8), so it is a lower bound on noise.

## 8. Label noise
- Position of the TOTAL tag when the amount repeats (train, 506 receipts with exactly one
  TOTAL word and a plain amount): amount appears once 150; repeated with the tag on the first
  occurrence 124; repeated with the tag on a later occurrence 232. No consistent position rule.
  Scoring by value instead of position lifts validation TOTAL F1 from 0.646 to 0.862, so much
  of the strict TOTAL error is position ambiguity.
  
- Receipt 0 (train) has two fields clearly wrong (company, total), with the address possibly incomplete:
  - Company: the real name ("tan woon yann", "BOOK TA .K (TAMAN DAYA) SDN BHD") is tagged O. Only "TAMAN DAYA," on the address line is tagged COMPANY.
  - Total: the tag is on the unit price `9.000`. The amounts `9.00` and "Round'd Total (RM): 9.00" are tagged O.
  - Address: possibly incomplete; "18," and "JOHOR." appear untagged, unverified.
  - Date covers `25/12/2018` only, not the time. Looks correct.
- HYPOTHESIS for the company error: the dataset builder matched the official company string against the OCR words, the match failed (spacing differs), and a partial match landed on a repeated phrase in the address. Not verified.
- Audit of the first 20 train receipts (judged by eye from the extracted strings only, not against the images):
  - COMPANY wrong in 1 of 20 (receipt 0)
  - TOTAL wrong in 1 of 20 (receipt 0)
  - Other 19 look plausible. I did not verify them against the images.
- Sample size is 20 and not random (first 20 rows). This is not a dataset-wide error rate. A random sample of 50-100 with image checks would give a better estimate.
- The 9 train receipts also present in test are dropped from training to prevent train/test leakage.

## 9. Oddities and open questions

- Duplicate measurement: 7 duplicate clusters in train, 3 duplicate clusters in test, and 9 train/test duplicate pairs. These counts are a lower bound because the matching rule misses receipts with a missing or wrong tag.
  - 12/15: confirmed by image.
  - 16/18: confirmed by image.
  - 453/test176: confirmed by image.
  - 471/472: different purchase.
  - The remaining clusters/pairs are identified by tag key and are not image-checked.
- Useful later as a real-data test case for Stage 3 (duplicate detection).
- Label scheme: no ORDER_ID or ITEM tags exist in SROIE (those 2 of my 6 fields come only from synthetic data). Receipts do contain invoice/document numbers (receipt 0 has "TD01167104") that are tagged O. This is the label-noise risk when mixing with synthetic data.
- Total can have more than one tagged word in some receipts (642 TOTAL words vs at most 624 receipts with a TOTAL). Not investigated.

## 10. Decisions this supports

- Chunk size 150 words: justified by section 5 (about 15-17% of receipts exceed it).
- Clamp-only box handling: section 3.
- Strict entity-level F1 (seqeval), not token accuracy: section 6.
- Read tag names from the dataset, never hardcode: section 2.
- Evaluate on SROIE test separately from synthetic and real sets: section 8 (SROIE labels are imperfect, so results must be interpreted with that in mind).

## 11. TODO (measure later)

- Check full-dataset box ranges (min/max, x1 < x0).
- Larger label-noise audit with images.