"""Downsample dense activity regions in the training split using KDE."""

from argparse import ArgumentParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "splits_activity" / "ml" / "original"
DEFAULT_TRAIN_FILE = "original_activity_ECFP6_2048_trn_seed0"


def format_number(value):
    """Format numeric parameters for stable output filenames."""
    if float(value).is_integer():
        return str(int(value))
    return str(value).replace(".", "p")


def decide_dense_region(df, top_percent):
    """Fit KDE and return the density threshold for dense regions."""
    import numpy as np
    from scipy.stats import gaussian_kde

    kde_model = gaussian_kde(df["activity_int"])
    density = kde_model(df["activity_int"])
    threshold = np.percentile(density, 100 - top_percent)

    return kde_model, threshold


def define_range(df, activity_range):
    """Filter rows to the requested integer activity range."""
    df = df.copy()
    min_val, max_val = activity_range
    df_filtered = df[(df["activity_int"] >= min_val) & (df["activity_int"] <= max_val)].copy()

    return df_filtered


def downsample(df, threshold, down_target_frac, min_frac):
    """Downsample dense activity groups and keep sparse samples unchanged."""
    import pandas as pd

    mask_dense = df["density"] > threshold
    df_dense = df[mask_dense].copy()
    df_sparse = df[~mask_dense].copy()

    density_per_group = df_dense.groupby("activity_int")["density"].mean()

    inv_density = 1 / density_per_group
    inv_density /= inv_density.max()
    inv_density = inv_density.clip(lower=min_frac)

    n_total = len(df_dense)
    n_sample_desired = int(n_total * down_target_frac)
    n_sample_current = (inv_density * df_dense.groupby("activity_int").size()).sum()
    scale_factor = n_sample_desired / n_sample_current

    final_frac = (inv_density * scale_factor).clip(upper=1.0)

    def sample_by_final_frac(x):
        frac = final_frac.loc[x.name]
        return x.sample(frac=frac, random_state=42)

    df_dense_sampled = df_dense.groupby("activity_int", group_keys=False).apply(sample_by_final_frac)

    df_concated = pd.concat([df_dense_sampled, df_sparse]).reset_index(drop=True)
    return df_concated.drop(columns=["activity_int", "density"])


def main(
    data_dir,
    filename,
    top_percent,
    down_target_frac,
    activity_range=(-200, 200),
    min_frac=0.01,
):
    """
    Read training data, fit KDE on rounded activity, downsample dense regions,
    and save the downsampled split.
    """
    import pandas as pd

    data_dir = Path(data_dir)

    df_trn = pd.read_csv(data_dir / f"{filename}.csv")
    df_trn = df_trn.copy()

    df_trn["activity_int"] = df_trn["activity"].round(0).astype(int)

    kde_model, threshold = decide_dense_region(df_trn, top_percent=top_percent)

    df_trn = define_range(df_trn, activity_range)

    density = kde_model(df_trn["activity_int"])
    df_trn["density"] = density

    df_trn_down = downsample(df_trn, threshold, down_target_frac=down_target_frac, min_frac=min_frac)
    print(f"Train: {len(df_trn)} -> {len(df_trn_down)}")

    frac_str = f"{down_target_frac:.2f}".replace(".", "p")
    top_percent_str = format_number(top_percent)
    filename_out = f"{filename}_top{top_percent_str}downsample_frac{frac_str}.csv"
    path_out = data_dir / filename_out
    df_trn_down.to_csv(path_out, index=False)
    print(f"Downsampling finished and saved to {path_out}")


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--filename", default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--top-percent", type=float, default=90)
    parser.add_argument("--down-target-frac", type=float, default=0.1)
    parser.add_argument("--min-frac", type=float, default=0.01)
    parser.add_argument("--min-activity", type=float, default=-200)
    parser.add_argument("--max-activity", type=float, default=200)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        data_dir=args.data_dir,
        filename=args.filename,
        top_percent=args.top_percent,
        down_target_frac=args.down_target_frac,
        activity_range=(args.min_activity, args.max_activity),
        min_frac=args.min_frac,
    )
