"""Prepare activity train/validation/test splits with molecular fingerprints."""

from argparse import ArgumentParser, RawTextHelpFormatter
import json
from pathlib import Path
import sys

from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ml.pipelines.features import (
    generate_padel_fingerprint,
    generate_rdkit_ecfp,
    prepare_splits_for_lowess_activity,
    prepare_splits_for_original_activity,
    preprocess_split_for_activity,
)


DEFAULT_RAW_FILE = PROJECT_ROOT / "data" / "raw" / "pubchem_assay_aid_588834.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "splits_activity" / "ml"


def prepare_splits_ml_for_activity(
    data_type,
    seed,
    package,
    ecfp_arg,
    fingerprint,
    ratio_trn,
    filepath,
    output_root=DEFAULT_OUTPUT_ROOT,
):
    """Run preprocessing, splitting, fingerprint generation, and split cleanup."""
    if data_type == "lowess":
        trn, val, tst = prepare_splits_for_lowess_activity(filepath, seed)
    elif data_type == "original":
        trn, val, tst = prepare_splits_for_original_activity(filepath, seed)
    else:
        raise ValueError("data_type must be 'original' or 'lowess'")

    is_ratio_trn = ratio_trn is not None and 0 < ratio_trn < 1
    if is_ratio_trn:
        _, trn = train_test_split(trn, test_size=ratio_trn, random_state=seed)

    datasets = [trn, val, tst]
    if package == "padel":
        trn, val, tst = [generate_padel_fingerprint(dataset, fingerprint) for dataset in datasets]
    elif package == "rdkit_ecfp":
        radius = ecfp_arg["radius"]
        fp_size = ecfp_arg["fpSize"]
        fingerprint = f"{fingerprint}{radius * 2}_{fp_size}"
        trn, val, tst = [generate_rdkit_ecfp(dataset, radius, fp_size) for dataset in datasets]
    else:
        raise ValueError("package must be 'padel' or 'rdkit_ecfp'")

    if is_ratio_trn:
        train_subdir = "different_trn_size"
        train_name = f"{data_type}_activity_{fingerprint}_trn{ratio_trn:.0%}_seed{seed}"
        datasets = [trn, trn]
        names = [train_name, f"{train_name}_non"]
        average_activity = [True, False]
    else:
        train_subdir = ""
        train_name = f"{data_type}_activity_{fingerprint}_trn_seed{seed}_with_conc"
        datasets = [trn, trn, val, tst]
        names = [
            train_name,
            f"{train_name}_non",
            f"{data_type}_activity_{fingerprint}_val_seed{seed}",
            f"{data_type}_activity_{fingerprint}_tst_seed{seed}",
        ]
        average_activity = [True, False, True, True]

    output_dir = Path(output_root) / data_type / train_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    return tuple(
        preprocess_split_for_activity(
            split=dataset,
            output_name=name,
            output_dir=output_dir,
            average_activity=average,
        )
        for dataset, name, average in zip(datasets, names, average_activity)
    )


def parse_args():
    parser = ArgumentParser(
        description=__doc__,
        epilog="""
Examples:
  python scripts/ml/prepare_activity_splits.py --data-type lowess --seed 4 --package rdkit_ecfp --ecfp-arg '{"radius":3,"fpSize":2048}' --fingerprint ECFP --ratio-trn 0.5
  python scripts/ml/prepare_activity_splits.py --data-type original --seed 0 --package rdkit_ecfp --fingerprint ECFP
""",
        formatter_class=RawTextHelpFormatter,
    )
    parser.add_argument("--data-type", required=True, choices=["original", "lowess"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--package", required=True, choices=["padel", "rdkit_ecfp"])
    parser.add_argument(
        "--ecfp-arg",
        type=json.loads,
        default={"radius": 3, "fpSize": 2048},
        help='JSON string for RDKit ECFP arguments, e.g. \'{"radius":3,"fpSize":2048}\'',
    )
    parser.add_argument("--fingerprint", required=True, choices=["ECFP", "CDKextended", "PubChem"])
    parser.add_argument("--ratio-trn", type=float, default=None)
    parser.add_argument("--filepath", type=Path, default=DEFAULT_RAW_FILE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_splits_ml_for_activity(
        data_type=args.data_type,
        seed=args.seed,
        package=args.package,
        ecfp_arg=args.ecfp_arg,
        fingerprint=args.fingerprint,
        ratio_trn=args.ratio_trn,
        filepath=args.filepath,
        output_root=args.output_root,
    )
