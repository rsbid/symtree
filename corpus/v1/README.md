# Golden corpus v1

This directory is the prediction contract. Each case contains:

| File | Meaning |
|---|---|
| `model.json` | CatBoost JSON export used by the JSON reader |
| `model.cbm` | the same model in the canonical container, for the `.cbm` reader |
| `rows.tsv` | feature rows in the model's flat feature order; `nan` marks a missing value |
| `expected.tsv` | reference raw value and probability (`-` when the loss has no probability) |
| `leaves.tsv` | the exact leaf index selected by every tree, one row per feature row |
| `manifest.toml` | CatBoost/Python versions, training parameters, tolerances |

`expected.tsv` is produced by Python-CatBoost, never by this crate. Do not hand-edit any file here:
regenerate with

```bash
python3 scripts/gen_corpus.py
```

A model file embeds a training timestamp, so regenerating every case rewrites every model even when
predictions are unchanged. Add a case with `--case NAME` (repeatable) to write only that directory.

Rows are typed by the model's feature map: a float column is a decimal number or `nan`, a
categorical column is the category string verbatim.

A diff in this directory means predictions moved. That is a release decision, not a test fix.
