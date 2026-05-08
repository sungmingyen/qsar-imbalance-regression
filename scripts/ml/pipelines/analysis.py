import os
import colorsys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch

import matplotlib.pyplot as plt

plt.style.use("ggplot")
import matplotlib as mpl
from matplotlib import font_manager as fm

font_path = os.path.join("..", "..", "resources", "font", "TimesNewRoman.ttf")
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    mpl.rcParams["font.family"] = prop.get_name()

def average_different_seeds(df):

    # 不參與平均  'hyperparams' 要拿掉
    non_computed_cols = ['trn_treat', 'val_treat', 'trn_average_target', 'trn_ratio', 'fingerprint', 'algorithm', 'task_target']
    # dict 不能作為key
    # df['hyperparams'] = df['hyperparams'].apply(lambda d: json.dumps(d, sort_keys=True) if isinstance(d, dict) else d)

    # 參與平均
    metric_cols = ['mae', 'mse' , 'r2', 'pearson', 'spearman']
    pattern = r'(' + '|'.join(metric_cols) + r')'
    computed_cols = df.filter(regex=pattern).columns.tolist()

    df_agg = df.groupby(non_computed_cols)[computed_cols].agg(['mean', 'std']).reset_index()
    df_agg.columns = [f"{col}_{agg}" if agg else col for col, agg in df_agg.columns]

    df_read = df_agg.copy()
    df_plt = df_agg.copy()
    
    # 用「mean ± std」格式合併
    for m in computed_cols:
        mean_col = f"{m}_mean"
        std_col  = f"{m}_std"

        # for readable
        df_read[m] = df_read.apply(lambda row: f"{row[mean_col]:.3f} ± {row[std_col]:.3f}", axis=1)
        # 刪掉欄位
        df_read.drop([mean_col, std_col], axis=1, inplace=True)

        # for readable
        df_plt[m] = df_plt.apply(lambda row: f"{row[mean_col]:.3f} ± {row[std_col]:.3f}", axis=1)

    return df_read, df_plt

# def normalize_hyperparams(df):
#     def convert(s):
#         try:
#             # 先轉成 Python dict
#             d = ast.literal_eval(s)
#             # 再轉成 JSON 格式字串，key 排序一致
#             return json.dumps(d, sort_keys=True)
#         except:
#             return s
#     df["hyperparams"] = df["hyperparams"].map(convert)
#     return df

def plot_ml_comparison_bar_list(fig_saved_name: str, exp_list: list, task_target: str, global_filters: dict = None, figsize: tuple = (18, 12)):
    algorithm_color_map = {
        "SVR":   "#FFAF00",
        "XGBRegressor":  "#29BDFD",       
        "RandomForestRegressor":   "#9DCA1C", 
        "LinearRegression":    "gray",     
        "LASSO": "orange",   
        "RIDGE": "red",          
        "LinearSVR":  "purple",   
        "NuSVR":  "brown",    
        "KNN":   "pink",     
        "GradientBoostingRegressor":   "#9DCA1C",     
        }
    
    report_dir = os.path.join("..", "..", "experiments", "ml", "ml_report", task_target)

    metric_cols = ['mae', 'mse', 'r2', 'pearson', 'spearman']
    n = len(exp_list)
    codes = [f"G{i+1}" for i in range(n)]
    x = np.arange(n)
    width = 0.35
    base_colors = plt.rcParams['axes.prop_cycle'].by_key()['color'][:n]

    # 初始化統計容器
    train_means = {m: [] for m in metric_cols}
    train_stds  = {m: [] for m in metric_cols}
    val_means   = {m: [] for m in metric_cols}
    val_stds    = {m: [] for m in metric_cols}
    full_labels = []
    algo = []

    for idx, (label, local_filters, filename) in enumerate(exp_list):
        df = pd.read_csv(os.path.join(report_dir, filename))
        # df = normalize_hyperparams(df)
        # 全域 filters
        if global_filters:
            for col, val in global_filters.items():
                df = df[df[col].isin(val)] if isinstance(val, (list, tuple, set)) else df[df[col] == val]

        # local filters
        if local_filters:
            for col, val in local_filters.items():
                df = df[df[col].isin(val)] if isinstance(val, (list, tuple, set)) else df[df[col] == val]
                algo.append(df["algorithm"].values[0])

        if df.empty:
            print(f"Warning: '{filename}' filter後無資料，請確認")
            break

        _, df_plt = agg = average_different_seeds(df)
        if df_plt.empty:
            print(f"Warning: '{filename}' agg後為空，請確認")
            break

        if len(df_plt) > 1:
            print(f"Warning: '{filename}' 有多筆結果，僅取第一筆")
            df_plt = df_plt.iloc[0]

        for m in metric_cols:
            train_means[m].append(df_plt[f"{m}_mean"])
            train_stds[m].append(df_plt[f"{m}_std"])
            val_means[m].append(df_plt[f"val_{m}_mean"])
            val_stds[m].append(df_plt[f"val_{m}_std"])

        full_labels.append(label)

    # 繪圖
    fig, axs = plt.subplots(3, 2, figsize=figsize)
    axs = axs.flatten()
    for i, m in enumerate(metric_cols):
        ax = axs[i]
        for j in range(n):
            # Train
            ax.bar(
                x[j] - width/2,
                train_means[m][j],
                width,
                yerr=train_stds[m][j],
                capsize=5,
                # color=base_colors[j],
                color=algorithm_color_map.get(algo[j]),
                edgecolor='none',
                zorder=1
            )
            # Val
            ax.bar(
                x[j] + width/2,
                val_means[m][j],
                width,
                yerr=val_stds[m][j],
                capsize=5,
                # color=base_colors[j],
                color=algorithm_color_map.get(algo[j]),
                edgecolor='none',
                alpha=0.5,
                zorder=1,
            )
        ax.set_title(m.capitalize())
        ax.set_xticks(x)
        ax.set_xticklabels(codes, ha='center')
        ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)

    # 最後一格 legend
    ax_legend = axs[-1]
    ax_legend.axis('off')
    handles = [Patch(facecolor=algorithm_color_map.get(algo[i]), edgecolor='none') for i in range(n)]
    ax_legend.legend(handles, [f"{codes[i]}: {full_labels[i]}" for i in range(n)], loc='center', ncol=1, frameon=False)

    plt.tight_layout()
    save_dir = os.path.join("..", "..", "experiments", "ml", "ml_fig")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f"{fig_saved_name}.png"), bbox_inches='tight')
    plt.show()

#############################################
