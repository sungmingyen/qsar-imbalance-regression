"""Resample an imbalanced activity training split with SMOGN."""

from argparse import ArgumentParser
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ml.pipelines.smogn_sampling import (
    filter_activity_range,
    read_training_split,
    save_resampled_split,
    smogn_manual_ctrl_points,
    smogn_original,
)


DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "splits_activity" / "ml" / "original"
DEFAULT_TRAIN_FILE = "original_activity_ECFP6_2048_trn_seed0"


def main(
    data_dir,
    filename,
    method,
    activity_range=(-200, 200),
    top_percent=90,
    rel_thres=0.8,
    samp_method="balance",
):
    """Read, optionally filter, resample, and save a training split."""
    df = read_training_split(data_dir, filename)
    df = filter_activity_range(df, activity_range).reset_index(drop=True)

    if method == "original":
        df_resampled = smogn_original(df, y="activity")
        suffix = "smogned_original"
    elif method == "kde-manual":
        df_resampled = smogn_manual_ctrl_points(
            df,
            y="activity",
            samp_method=samp_method,
            top_percent=top_percent,
            rel_thres=rel_thres,
        )
        top_label = int(top_percent) if float(top_percent).is_integer() else str(top_percent).replace(".", "p")
        rel_label = str(rel_thres).replace(".", "p")
        suffix = f"smogned_kde_top{top_label}_rel{rel_label}"
    else:
        raise ValueError("method must be 'original' or 'kde-manual'")

    return save_resampled_split(df_resampled, data_dir, filename, suffix)


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--filename", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--method", choices=["original", "kde-manual"], default="kde-manual")
    parser.add_argument("--top-percent", type=float, default=90)
    parser.add_argument("--rel-thres", type=float, default=0.8)
    parser.add_argument("--samp-method", choices=["balance", "extreme"], default="balance")
    parser.add_argument("--min-activity", type=float, default=-200)
    parser.add_argument("--max-activity", type=float, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        data_dir=args.data_dir,
        filename=args.filename,
        method=args.method,
        activity_range=(args.min_activity, args.max_activity),
        top_percent=args.top_percent,
        rel_thres=args.rel_thres,
        samp_method=args.samp_method,
    )
