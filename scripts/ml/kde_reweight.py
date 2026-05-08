"""Create inverse-density KDE sample weights for the training split."""

from argparse import ArgumentParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "splits_activity" / "ml" / "original"
DEFAULT_TRAIN_FILE = "original_activity_ECFP6_2048_trn_seed0"


def reweight_kde_reciprocal_upper_limit(df, clip_upper_quantile):
    """Add normalized inverse-density weights based on activity KDE."""
    from scipy.stats import gaussian_kde

    df = df.copy()

    kde = gaussian_kde(df["activity"])
    df["density"] = kde(df["activity"])

    epsilon = 1e-6
    df["weight"] = 1 / (df["density"] + epsilon)

    df["weight"] = df["weight"].clip(upper=df["weight"].quantile(clip_upper_quantile))
    df["weight"] = df["weight"] / df["weight"].min()

    return df.drop(columns=["density"])


def main(data_dir, filename, clip_upper_quantile, activity_range=(-200, 200)):
    """
    Read training data, filter activity range, fit KDE, add clipped inverse-density
    weights, and save the weighted split.
    """
    import pandas as pd

    data_dir = Path(data_dir)

    df_trn = pd.read_csv(data_dir / f"{filename}.csv")
    df_trn = df_trn.copy()

    min_val, max_val = activity_range
    df_trn = df_trn[(df_trn["activity"] >= min_val) & (df_trn["activity"] <= max_val)].copy()

    df_trn_reweight = reweight_kde_reciprocal_upper_limit(
        df_trn,
        clip_upper_quantile=clip_upper_quantile,
    )

    quantile_str = f"{clip_upper_quantile:.2f}".replace(".", "p")
    filename_out = f"{filename}_kde_weight_upper{quantile_str}.csv"
    path_out = data_dir / filename_out
    df_trn_reweight.to_csv(path_out, index=False)

    print(f"KDE reweighting finished and saved to {path_out}")


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--filename", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--clip-upper-quantile", type=float, default=0.9)
    parser.add_argument("--min-activity", type=float, default=-200)
    parser.add_argument("--max-activity", type=float, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        data_dir=args.data_dir,
        filename=args.filename,
        clip_upper_quantile=args.clip_upper_quantile,
        activity_range=(args.min_activity, args.max_activity),
    )
