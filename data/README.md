# Data

This project uses PubChem BioAssay data and generated train/validation/test feature splits.

## Raw data

The raw assay table is PubChem BioAssay AID 588834. It is not committed to Git.

Download it with:

```bash
python scripts/data/download_pubchem_assay.py
```

This creates:

```text
data/raw/pubchem_assay_aid_588834.csv
```

## Generated or external data

The processed split files under `data/splits_activity/` can be hundreds of MB and are ignored by Git. To reproduce the current local workflow, place files with this naming pattern under:

```text
data/splits_activity/ml/original/
```

Expected base training split:

```text
original_activity_ECFP6_2048_trn_seed0.csv
```

The scripts derive validation and test filenames by replacing `trn` with `val` and `tst`.
