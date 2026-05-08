"""Remove activity outliers from train/validation/test CSV splits."""

from argparse import ArgumentParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "splits_activity" / "ml" / "original"
DEFAULT_TRAIN_FILE = "original_activity_ECFP6_2048_trn_seed0"


def format_number(value):
    """Format numeric parameters for stable output filenames."""
    if float(value).is_integer():
        return str(abs(int(value)))
    return str(abs(value)).replace(".", "p")


def remove_outliers(df_trn, df_val, df_tst, activity_range=(-200, 200)):
    """Filter rows whose activity values are outside the provided range."""
    min_val, max_val = activity_range

    df_trn_filtered = df_trn[
        (df_trn["activity"] >= min_val) & (df_trn["activity"] <= max_val)
    ].copy()
    df_val_filtered = df_val[
        (df_val["activity"] >= min_val) & (df_val["activity"] <= max_val)
    ].copy()
    df_tst_filtered = df_tst[
        (df_tst["activity"] >= min_val) & (df_tst["activity"] <= max_val)
    ].copy()

    print(f"Train: {len(df_trn)} -> {len(df_trn_filtered)}")
    print(f"Val:   {len(df_val)} -> {len(df_val_filtered)}")
    print(f"Test:  {len(df_tst)} -> {len(df_tst_filtered)}")

    return df_trn_filtered, df_val_filtered, df_tst_filtered


def main(data_dir, train_filename, activity_range=(-200, 200)):
    """Read train/validation/test CSV splits, filter activity outliers, and save."""
    import pandas as pd

    data_dir = Path(data_dir)
    val_filename = train_filename.replace("trn", "val")
    tst_filename = train_filename.replace("trn", "tst")

    df_trn = pd.read_csv(data_dir / f"{train_filename}.csv")
    df_val = pd.read_csv(data_dir / f"{val_filename}.csv")
    df_tst = pd.read_csv(data_dir / f"{tst_filename}.csv")

    filtered_splits = remove_outliers(
        df_trn,
        df_val,
        df_tst,
        activity_range=activity_range,
    )

    min_val, max_val = activity_range
    min_label = format_number(min_val)
    max_label = format_number(max_val)
    for split_filename, df_filtered in zip(
        [train_filename, val_filename, tst_filename],
        filtered_splits,
    ):
        filename_out = f"{split_filename}_remove_pos{max_label}_neg{min_label}.csv"
        path_out = data_dir / filename_out
        df_filtered.to_csv(path_out, index=False)
        print(f"Outliers removed and saved to {path_out}")


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--train-filename", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--min-activity", type=float, default=-200)
    parser.add_argument("--max-activity", type=float, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        data_dir=args.data_dir,
        train_filename=args.train_filename,
        activity_range=(args.min_activity, args.max_activity),
    )
