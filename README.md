# QSAR Imbalance Regression

Utilities for QSAR activity regression experiments on imbalanced activity distributions. The current scripts focus on preparing machine-learning train/validation/test splits by removing activity outliers, applying KDE-based inverse-density sample weights, and downsampling dense activity regions.

## Project Structure

```text
.
├── data/
│   ├── raw/
│   │   └── pubchem_assay_aid_588834.csv  # downloaded, ignored by Git
│   └── splits_activity/
│       └── ml/original/          # generated large CSV splits, ignored by Git
├── scripts/
│   ├── data/
│   │   └── download_pubchem_assay.py
│   └── ml/
│       ├── pipelines/
│       │   ├── analysis.py
│       │   ├── features.py
│       │   ├── fit_best_hyperparameters.py
│       │   ├── randomized_search.py
│       │   ├── smogn_sampling.py
│       │   └── train_grid.py
│       ├── fit_best_hyperparameters.py
│       ├── kde_downsample.py
│       ├── kde_reweight.py
│       ├── pick_best_hyperparameters.py
│       ├── prepare_activity_splits.py
│       ├── smogn_resample.py
│       └── remove_outliers.py
├── Dockerfile
├── compose.yaml
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Data Policy

The raw assay data is PubChem BioAssay AID 588834. It is downloaded from PubChem PUG-REST and local raw CSV files are intentionally ignored by Git:

```text
https://pubchem.ncbi.nlm.nih.gov/rest/pug/assay/aid/588834/CSV
```

Download it with:

```bash
python scripts/data/download_pubchem_assay.py
```

Generated split files under `data/splits_activity/` are also intentionally ignored because several local CSVs are larger than GitHub's normal file-size limits. Keep them locally, store them in a release asset, Git LFS, or an external data archive if they need to be shared.

The scripts expect the base training split at:

```text
data/splits_activity/ml/original/original_activity_ECFP6_2048_trn_seed0.csv
```

Validation and test files are inferred by replacing `trn` with `val` and `tst` in the training filename.

## Setup

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Docker Setup

Build the Docker image from the repository root:

```bash
docker build -t qsar-imbalance-regression .
```

Or build it with Docker Compose:

```bash
docker compose build
```

The container mounts the local `data/` directory so downloaded raw files and generated split CSVs stay on the host machine.

## Usage

Run commands from the repository root.

Download the raw PubChem BioAssay AID 588834 table:

```bash
python scripts/data/download_pubchem_assay.py
```

Using Docker:

```bash
docker run --rm -v "$PWD/data:/app/data" qsar-imbalance-regression \
  python scripts/data/download_pubchem_assay.py
```

Using Docker Compose:

```bash
docker compose run --rm qsar python scripts/data/download_pubchem_assay.py
```

Remove activity outliers from train/validation/test splits:

```bash
python scripts/ml/remove_outliers.py \
  --data-dir data/splits_activity/ml/original \
  --train-filename original_activity_ECFP6_2048_trn_seed0 \
  --min-activity -200 \
  --max-activity 200
```

Using Docker Compose:

```bash
docker compose run --rm qsar python scripts/ml/remove_outliers.py \
  --data-dir data/splits_activity/ml/original \
  --train-filename original_activity_ECFP6_2048_trn_seed0 \
  --min-activity -200 \
  --max-activity 200
```

Create KDE inverse-density weights for the training split:

```bash
python scripts/ml/kde_reweight.py \
  --data-dir data/splits_activity/ml/original \
  --filename original_activity_ECFP6_2048_trn_seed0 \
  --clip-upper-quantile 0.9
```

Using Docker Compose:

```bash
docker compose run --rm qsar python scripts/ml/kde_reweight.py \
  --data-dir data/splits_activity/ml/original \
  --filename original_activity_ECFP6_2048_trn_seed0 \
  --clip-upper-quantile 0.9
```

Downsample dense activity regions in the training split:

```bash
python scripts/ml/kde_downsample.py \
  --data-dir data/splits_activity/ml/original \
  --filename original_activity_ECFP6_2048_trn_seed0 \
  --top-percent 90 \
  --down-target-frac 0.1
```

Prepare activity splits and RDKit ECFP features from the raw assay table:

```bash
python scripts/ml/prepare_activity_splits.py \
  --data-type original \
  --seed 0 \
  --package rdkit_ecfp \
  --fingerprint ECFP \
  --ecfp-arg '{"radius":3,"fpSize":2048}'
```

Resample an imbalanced training split with SMOGN and KDE-derived manual relevance control points:

```bash
python scripts/ml/smogn_resample.py \
  --data-dir data/splits_activity/ml/original \
  --filename original_activity_ECFP6_2048_trn_seed0 \
  --method kde-manual \
  --top-percent 90 \
  --rel-thres 0.8
```

Using Docker Compose:

```bash
docker compose run --rm qsar python scripts/ml/kde_downsample.py \
  --data-dir data/splits_activity/ml/original \
  --filename original_activity_ECFP6_2048_trn_seed0 \
  --top-percent 90 \
  --down-target-frac 0.1
```

## ML Training Pipelines

Reusable training and analysis helpers live under `scripts/ml/pipelines/`:

- `features.py`: raw PubChem assay preprocessing, train/validation/test splitting, ECFP feature generation, and activity/AC50 cleanup.
- `train_grid.py`: grid-style model fitting and reporting.
- `randomized_search.py`: randomized hyperparameter search, best-parameter refitting, stratified metrics, and goodness-of-fit plots.
- `fit_best_hyperparameters.py`: refit models from saved best hyperparameter dictionaries.
- `analysis.py`: comparison plots for saved ML experiment reports.
- `smogn_sampling.py`: SMOGN resampling helpers, including KDE-derived manual relevance control points.

Runnable examples are provided in `scripts/ml/`:

```bash
python scripts/ml/pick_best_hyperparameters.py \
  --keyword random_search \
  --algorithm RandomForestRegressor \
  --trn-ratio 0.5

python scripts/ml/fit_best_hyperparameters.py
```

With Docker Compose:

```bash
docker compose run --rm qsar python scripts/ml/pick_best_hyperparameters.py \
  --keyword random_search \
  --algorithm RandomForestRegressor \
  --trn-ratio 0.5
```

The training pipelines expect generated feature splits under `data/splits_activity/` and write reports, fitted models, figures, and hyperparameter pickles under `experiments/`. The `experiments/` directory is intentionally ignored by Git.

## Script Outputs

The scripts write CSV outputs next to the input split files:

- `remove_outliers.py`: `*_remove_pos200_neg200.csv`
- `kde_reweight.py`: `*_kde_weight_upper0p90.csv`
- `kde_downsample.py`: `*_top90downsample_frac0p10.csv`
- `prepare_activity_splits.py`: generated activity split CSVs under `data/splits_activity/ml/<data-type>/`
- `smogn_resample.py`: `*_smogned_original.csv` or `*_smogned_kde_top*_rel*.csv`

## GitHub Checklist

Before pushing:

1. Initialize Git if needed: `git init`
2. Review files that will be committed: `git status --short`
3. Confirm large generated CSVs under `data/splits_activity/` are ignored.
4. Choose and add a license if this repository will be public.
5. Commit: `git add . && git commit -m "Prepare project for GitHub"`

## Notes

- The raw PubChem CSV is downloaded locally and documented under `data/README.md`.
- Processed feature splits use `conc_log`, `ECFP6_1` to `ECFP6_2048`, and `activity` columns.
- The project currently provides data-preparation utilities, not model-training scripts.
