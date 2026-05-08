"""SMOGN resampling helpers for imbalanced activity regression splits."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def read_training_split(data_dir, filename):
    """Read a training split CSV by stem from a data directory."""
    return pd.read_csv(Path(data_dir) / f"{filename}.csv")


def filter_activity_range(df, activity_range):
    """Filter rows to the requested activity range."""
    min_val, max_val = activity_range
    return df[(df["activity"] >= min_val) & (df["activity"] <= max_val)].copy()


def manual_define_ctrl_point_kde(df, top_percent, rel_thres=0.8):
    """Define manual SMOGN relevance control points from dense KDE regions."""
    df = df.copy()
    df["activity_int"] = df["activity"].round(0).astype(int)
    kde_trn = gaussian_kde(df["activity_int"])
    density = kde_trn(df["activity_int"])
    df["density"] = density

    threshold = np.percentile(density, 100 - top_percent)
    df_dense = df[df["density"] > threshold]
    if df_dense.empty:
        raise ValueError("No dense activity region found. Try a larger --top-percent.")

    points = [
        [float(df["activity"].min()), 1, 0],
        [float(df_dense["activity"].min()), rel_thres, 0],
        [float(df_dense["activity"].mode()[0]), 0, 0],
        [float(df_dense["activity"].max()), rel_thres, 0],
        [float(df["activity"].max()), 1, 0],
    ]

    unique_points = {}
    for x_value, relevance, slope in points:
        if x_value not in unique_points:
            unique_points[x_value] = [x_value, relevance, slope]
        else:
            unique_points[x_value][1] = min(unique_points[x_value][1], relevance)

    deduped_points = [unique_points[x_value] for x_value in sorted(unique_points)]
    if len(deduped_points) < 3:
        raise ValueError("Manual SMOGN control points require at least three unique activity values.")

    return deduped_points


def smogn_original(df, y="activity", **kwargs):
    """Run the default smogn.smoter algorithm."""
    import smogn

    return smogn.smoter(data=df.reset_index(drop=True), y=y, **kwargs)


def smogn_manual_ctrl_points(
    df,
    y="activity",
    samp_method="balance",
    manual_ctrl_points=None,
    rel_thres=0.8,
    top_percent=90,
    **kwargs,
):
    """Run SMOGN with manual KDE-derived relevance control points."""
    import smogn

    if manual_ctrl_points is None:
        manual_ctrl_points = manual_define_ctrl_point_kde(
            df=df,
            top_percent=top_percent,
            rel_thres=rel_thres,
        )

    return smogn.smoter(
        data=df.reset_index(drop=True),
        y=y,
        samp_method=samp_method,
        rel_thres=rel_thres,
        rel_method="manual",
        rel_ctrl_pts_rg=manual_ctrl_points,
        **kwargs,
    )


def save_resampled_split(df, data_dir, filename, suffix):
    """Save a resampled split next to the input file."""
    output_path = Path(data_dir) / f"{filename}_{suffix}.csv"
    df.to_csv(output_path, index=False)
    print(f"SMOGN resampling finished and saved to {output_path}")
    return output_path
