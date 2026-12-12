A seller uploads a bill (photo or PDF) or forwards the merchant's order email, plus photos of the product. The system answers one question: can we trust this listing? If yes, it publishes the listing. Buyers can search and buy.
Seller uploads bill + product photos
   -> [1] Extract fields (merchant, date, order ID, item, price)
   -> [2] Check the date is within the allowed window for that category
   -> [3] Duplicate check (same bill used before?)
   -> [4] Authenticity check (forged bill? valid DKIM email?)
   -> [5] Match the product photos to the bill's item
   -> Risk score -> auto-approve / human review / reject
   -> Listing goes live, buyers search it


stage 0:
`labels.py` is the one file that decides what each model output number means, so that the data, the model, the generator and the evaluation all agree on it.

## The problem it solves

A model only outputs numbers. For every word on a receipt, LayoutLMv3 produces a score for each class, and the highest score wins. Class 0 means nothing to the model, and neither does class 7. We attach the meaning, for example 7 = "B-TOTAL". This mapping has to be identical everywhere:

- when we convert the dataset's labels into numbers for training,
- when we build the model with the right number of outputs,
- when the synthetic generator writes its labels,
- when we turn the model's predicted numbers back into field names for evaluation.

If any two of those disagree, nothing crashes. The model quietly learns the wrong thing. For example, if the generator thought id 7 was `B-TOTAL` and SROIE's conversion thought it was `B-DATE`, training would mix the two and give bad F1 with no error message. That's why the mapping lives in one file that everything imports, and why we have a test that checks the generator and `labels.py` agree.

## Why BIO tags instead of just "this word is TOTAL"

The model labels each word on its own, but fields often span several words:

```
Company:  GREENLEAF  BAKERY  LLP        -> B-COMPANY I-COMPANY I-COMPANY
Date:     12  Jan  2026                  -> B-DATE    I-DATE    I-DATE
```

`B-` (begin) marks the first word of a field and `I-` (inside) marks a continuation. This lets you reconstruct exact spans afterwards, and it separates two fields of the same type that sit next to each other (the second starts with a fresh `B-`). It also makes evaluation strict: a predicted span only counts if both its start and end are right.

## Why we define 13 labels when SROIE only has 4 fields

The model's output layer has a fixed size, set when you create it. If we trained on SROIE with 5 output classes, then later wanted `ORDER_ID` and `ITEM`, we'd have to change the model's shape and retrain from scratch. By declaring all six fields now (1 `O` + 6 fields × 2 tags = 13), the same model definition works for SROIE-only training and for SROIE plus synthetic data. During SROIE-only training, the `ORDER_ID` and `ITEM` outputs simply never get a correct example.

## Why `to_bio` exists

SROIE tags each word as `S-COMPANY`, `S-DATE` and so on, with no begin/inside distinction. Our synthetic data is BIO. The model needs one scheme, so `to_bio` converts SROIE's tags: a word starts a new span if the previous word wasn't the same field, otherwise it continues it. Its known weakness is that two separate entities of the same field sitting right next to each other would be merged into one. For SROIE that's acceptable, and you should be able to say so.

## How we build it, and why in this order

1. **`FIELDS`.** The fixed list of fields we care about.
2. **`LABELS`**, built from `FIELDS`. Because it's derived, adding a field later is a one-line change, with no 13 strings to edit by hand.
3. **`LABEL2ID` and `ID2LABEL`.** Two lookup tables, one for turning names into numbers for training and one for turning predictions back into names. `O` must be 0 by convention. This is separate from `-100`, which is the "ignore this position" marker used in the loss, and we'll meet that in Stage 1.
4. **`to_bio`.** It's the only part with real logic, so it comes last and test-first. You write the tests with your expected outputs, then write the function until they pass. When data conversion is wrong, the failure is silent, and a test is the only thing that will catch it.

The idea to keep for interviews: a lot of ML bugs come from two parts of the system disagreeing on a convention, not from the model. Keeping each convention in a single tested place is a cheap way to avoid them.

Do your own pass at the TODOs. If a design choice in step 4 isn't clear, ask me about that choice before writing it.