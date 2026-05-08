import pandas as pd 
import numpy as np
import pickle 
import os
import time
import csv
import json
import joblib
from datetime import datetime
import argparse
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
import matplotlib.pyplot as plt

plt.style.use("ggplot")
import matplotlib as mpl
from matplotlib import font_manager as fm

font_path = os.path.join("..", "..", "resources", "font", "TimesNewRoman.ttf")
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    mpl.rcParams["font.family"] = prop.get_name()

def load_split_data(task_target, data_type_map, fp, random_seed, trn_average_target=True, ratio_trn=None):
    """
    根據任務與資料來源，讀取 trn/val 資料

    Parameters:
        task_target (str): "activity" or "ac50"
        data_type_map (dict): {"trn": "lowess", "val": "original"} or {"trn": "", "val": ""}
        fp (str): fingerprint 名稱
        random_seed (int): 隨機種子
        trn_average_target (bool): 是否平均 trn replicate
        ratio_trn (float or None): 如果指定，只取部分 trn 資料

    Returns:
        tuple: (trn_df, val_df)
    """
    if task_target == "ac50":
        data_type_map = {"trn": "", "val": ""}
    elif task_target == "activity":
        if data_type_map is None or any(data_type_map.get(k) is None for k in ["trn", "val"]):
            raise ValueError("[❌] 請提供 data_type_map['trn'] 與 data_type_map['val']，不能為 None")
        # if data_type_map is None or not all(k in data_type_map for k in ["trn", "val"]):
        #     raise ValueError("When predicting activity, data_type_map must include both 'trn' and 'val'")

    df_split_list = []
    for split in ["trn", "val"]:
        data_type_subdir = data_type_map[split]

        if task_target == "ac50":
            prefix_split = task_target
        else:
            prefix_split = f"{data_type_subdir}_{task_target}"

        if split == "trn" and ratio_trn:
            trn_size_subdir = "different_trn_size"
            split_name = f"{prefix_split}_{fp}_{split}{ratio_trn:.0%}_seed{random_seed}"
        else:
            trn_size_subdir = ""
            split_name = f"{prefix_split}_{fp}_{split}_seed{random_seed}"

        if split == "trn" and not trn_average_target:
            split_name += "_non"

        path = os.path.join("..", "..", "data", f"splits_{task_target}", "ml", data_type_subdir, trn_size_subdir, f"{split_name}.csv")
        df_split = pd.read_csv(path)
        df_split_list.append(df_split)

    return tuple(df_split_list)

def save_setting(timestamp, setting_dict, setting_dir):
    """
    
    """
    # 建立資料夾（如不存在）
    os.makedirs(setting_dir, exist_ok=True)

    # 設定檔案路徑
    task_target = setting_dict["task_target"]
    csv_path = os.path.join(setting_dir, f"ml_{task_target}_setting.csv")
    txt_path = os.path.join(setting_dir, f"ml_{task_target}_setting.txt")

    # 儲存為 CSV
    csv_exists = os.path.exists(csv_path)
    with open(csv_path, mode='a', newline='') as f_csv:
        writer = csv.writer(f_csv)
        if not csv_exists:
            writer.writerow(["timestamp", "key", "value"])  # header
        for key, value in setting_dict.items():
            writer.writerow([timestamp, key, value])
        writer.writerow([])  # 分隔空行

    # 儲存為 TXT
    with open(txt_path, mode='a') as f_txt:
        f_txt.write(f"\n=== {timestamp} ===\n")
        for key, value in setting_dict.items():
            f_txt.write(f"{key}: {value}\n")


def split_x_y(df, task_target):

    df = df.replace([np.inf, -np.inf], np.nan).dropna() 
    y = df[task_target]
    # X = df.drop(columns=["SMILES", task_target])
    X = df.drop(columns=[ task_target])
    return X, y

def evaluate(model, name, X, y): # df could be trn, val, tst
    y_pred = model.predict(X)

    mse = mean_squared_error(y, y_pred)
    # rmse = np.sqrt(mse)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)

    '''
    Based on the formula of Pearson or Spearman, the correlation
    coefficient could not be defined when the sd is zero.
    (ie.denominator cannot be zero)
    protection should be encapsulaztion.
    '''
    if np.std(y_pred) == 0 or np.std(y) == 0:
        pearson_corr = np.nan
        spearman_corr = np.nan
    else:
        pearson_corr, _ = pearsonr(y, y_pred)
        spearman_corr, _ = spearmanr(y, y_pred)

    metric_dict = {
            f"{name}mae": mae, f"{name}mse": mse,
            f"{name}r2": r2, f"{name}pearson": pearson_corr,
            f"{name}spearman": spearman_corr }

    detail = { f"{name}_y_true": y, f"{name}_y_pred": y_pred}

    return metric_dict, detail
def model_predict(model, name, X, y):
    y_pred = model.predict(X)
    detail_dict = { f"{name}y_true": y, f"{name}y_pred": y_pred}
    return detail_dict

def metric_calculation(name, df):

    y = df["y_true"]
    y_pred = df["y_pred"]

    # mse = mean_squared_error(y, y_pred)
    # mae = mean_absolute_error(y, y_pred)
    mae = np.mean(np.abs(y- y_pred))
    mse = np.mean((y- y_pred) ** 2)

    if len(df) > 1:
        r2 = r2_score(y, y_pred)

        if np.std(y_pred) == 0 or np.std(y) == 0:
            pearson = np.nan
            spearman = np.nan
        else:
            pearson, _ = pearsonr(y, y_pred)
            spearman, _ = spearmanr(y, y_pred)
    else:
        r2, pearson, spearman = np.nan, np.nan, np.nan

    metric_dict = {"n": len(y), f"{name}mae": mae, f"{name}mse": mse, f"{name}r2": r2, f"{name}pearson": pearson, f"{name}spearman": spearman }

    return metric_dict


def evaluate_stratified(name, detail_dict, bin_edges): 

    y = detail_dict[f"{name}y_true"]
    y_pred = detail_dict[f"{name}y_pred"]


    # 建立 bin
    bin_labels = [f"[{bin_edges[i]},{bin_edges[i+1]})" for i in range(len(bin_edges)-1)]
    df = pd.DataFrame({"y_true": y, "y_pred": y_pred})
    df["bin"] = pd.cut(df["y_true"], bins=bin_edges, labels=bin_labels, include_lowest=True)

    # 計算每個 bin 的 metric 
    stats_ = {}
    for b in df["bin"].cat.categories:
        sub = df[df["bin"] == b]

        stats_[b] = metric_calculation(name, sub)
    df_metric = pd.DataFrame(stats_)

    total = {}
    total["total"]= metric_calculation(name, df)
    df_total = pd.DataFrame(total)

    df_combined_metric = pd.concat([df_metric, df_total], axis=1).T.reset_index().rename(columns={"index": "bin"})

    return df_combined_metric

    

def tune(trn_type, val_type, task_target, configurations, trn, val, fp, random_seed, standard_scaler, save_model=None, model_dir=None):
    '''
    sub-pipeline of split_x_y and evaluate

    configurations need follow the following format:

    configs = [
    (Lasso, [{'alpha': 0.1, 'max_iter': 1000}, {'alpha': 1.0, 'max_iter': 1000}]),
    (LinearRegression, [{'fit_intercept': True, 'n_jobs': None}, {'fit_intercept': False, 'n_jobs': None}]) ]

    '''

    trn_X, trn_y = split_x_y(df=trn, task_target= task_target)
    val_X, val_y = split_x_y(df=val, task_target= task_target)

    

    results = []
    scale_variant_models = {SVR, LinearSVR, NuSVR, KNeighborsRegressor}
    for (algorithm, hp_set) in configurations:
        for hp in hp_set:
            start_time = time.time()
            best_iteration = None
            if algorithm in scale_variant_models and standard_scaler:
                model = make_pipeline(StandardScaler(), algorithm(**hp))
            else:
                model = algorithm(**hp)

            try:
                if "early_stopping_rounds" in model.get_params():
                    # model.set_params(eval_metric="rmse")
                    # model.set_params(early_stopping_rounds=30)
                    model.fit(
                        trn_X, trn_y,
                        eval_set=[(val_X, val_y)],
                        verbose=False
                    )
                    # ⚠️ 這裡做屬性檢查（有 early stop 才有 best_iteration_）
                    if hasattr(model, "best_iteration"):
                        best_iteration = model.best_iteration
                        print(f"early stop at iteration (from 0): {best_iteration}" )
                    else:
                        print("early stop is used in xgbr")
                else:
                    model.fit(trn_X, trn_y)
            except Exception as e:
                print(f"[Error] model={model.__class__.__name__}, params={hp}")
                print(e)

            if isinstance(model, Pipeline):
                algo_name = model.steps[-1][1].__class__.__name__
            else:
                algo_name = model.__class__.__name__

            if save_model:
                hp_str = '__'.join([f"{k}_{v}" for k, v in hp.items()])
                setting = f'trn_{trn_type}_val_{val_type}_{hp_str}'
                filepath = os.path.join(model_dir, algo_name, setting, f"{setting}_seed{random_seed}.pkl")
                os.makedirs(os.path.dirname(filepath), exist_ok=True)
                joblib.dump(model, filepath)
            end_time = time.time()
            elapsed_time = end_time - start_time
            trn_result = evaluate(model, '', trn_X, trn_y)
            val_result = evaluate(model, 'val_', val_X, val_y)
            result = {**trn_result, **val_result}
            result["fingerprint"] = fp
            result["seed"] = random_seed
            result["algorithm"] = algo_name
            result["hyperparams"] = hp
            result["traintime_sec"] = elapsed_time
            result["best_iteration"] = best_iteration
            results.append(result)

    model_eval = pd.DataFrame(results)
    return model_eval

def average_different_seeds(df):

    # 不參與平均
    non_computed_cols = ['fingerprint', 'algorithm', 'hyperparams', 'task_target', 'trn_treat', 'val_treat', 'trn_average_target', 'trn_ratio']
    # dict 不能作為key
    df['hyperparams'] = df['hyperparams'].apply(lambda d: json.dumps(d, sort_keys=True) if isinstance(d, dict) else d)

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


def write_readable_txt(df, path):
    """
    將 DataFrame (已含格式化的 mae, val_mae… 欄位) 以對齊欄位寬度的文字表格寫入 path，
    並且同一個 metric 交錯列出：先 trn 版本，再 val_ 版本。
    """
    # 1. 你當初平均時用的 metrics 清單
    computed = ['mae', 'mse', 'r2', 'pearson', 'spearman']

    # 2. 把「訓練/驗證」欄位攤平成 ordered list
    metric_names = []
    for m in computed:
        if m in df.columns:
            metric_names.append(m)
        vm = f"val_{m}"
        if vm in df.columns:
            metric_names.append(vm)

    # 3. 其餘欄位都當作 other_cols（保持原出現順序）
    other_cols = [c for c in df.columns if c not in metric_names]

    # 4. 最終順序
    ordered_cols = other_cols + metric_names

    # 5. 組顯示用的 DataFrame（全部轉成 str）
    disp = df[ordered_cols].astype(str)

    # 6. 計算每欄最寬度
    col_widths = {
        c: max(disp[c].map(len).max(), len(c))
        for c in disp.columns
    }

    # 7. 組 header / 分隔線
    header  = " | ".join(c.ljust(col_widths[c]) for c in disp.columns)
    divider = "-+-".join("-" * col_widths[c] for c in disp.columns)

    # 8. 組每列文字
    lines = [header, divider] + [
        " | ".join(str(r[c]).ljust(col_widths[c]) for c in disp.columns)
        for _, r in disp.iterrows()
    ]

    # 9. 寫出檔案
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))


def plot_metrics_grid_with_details_and_save(df_agg, save_path, fingerprint_name):
    """
    把五個 metric 畫在一張 3x2 圖上，橫軸為 G1…G4（算法+超參組合），
    第六格同時顯示圖例與文字說明，並存成 PNG。
    """
    
    abb_map = {
        "LinearRegression":          "LR",
        "Lasso":                     "LASSO",
        "Ridge":                     "RIDGE",
        "SVR":                       "SVR",
        "LinearSVR":                 "LSVR",
        "NuSVR":                     "NSVR",
        "KNeighborsRegressor":       "KNN",
        "XGBRegressor":              "XGBR",
        "GradientBoostingRegressor": "GBR",
        "RandomForestRegressor":     "RFR", 
        }

    abb_color_map = {
        "SVR":   "#FFAF00",
        "XGBR":  "#29BDFD",       
        "RFR":   "#9DCA1C", 
        "LR":    "gray",     
        "LASSO": "orange",   
        "RIDGE": "red",          
        "LSVR":  "purple",   
        "NSVR":  "brown",    
        "KNN":   "pink",     
        "GBR":   "#9DCA1C",     
        }

    # 1. 生成所有 (algorithm, hyperparams) 組合並指派 G1...Gn
    df_agg['algorithm'] = df_agg['algorithm'].map(abb_map)
    combos = df_agg[['algorithm','hyperparams']].drop_duplicates().values.tolist()
    group_map = { (algo, hp): f"G{i+1}" for i, (algo, hp) in enumerate(combos) }

    # 2. 在 df_agg 上添加 group
    df = df_agg.copy()
    df['group'] = df.apply(lambda r: group_map[(r['algorithm'], r['hyperparams'])], axis=1)

    # 3. 定義 metrics, splits 及顏色
    metrics = ['mae','mse','r2','pearson','spearman']
    splits  = ['trn','val']
    # colors  = plt.rcParams['axes.prop_cycle'].by_key()['color']

    # 4. 建立 3x2 子圖，並初始化 legend 容器
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    axes = axes.flatten()
    legend_handles = []
    legend_labels = []

    # 5. x 軸位置設定
    groups = [group_map[(algo, hp)] for algo, hp in combos]
    x = np.arange(len(groups))
    total_w = 0.8
    bar_w   = total_w / 2  # trn/val bar 各半

    # 6. 繪製五個 metric
    for idx, m in enumerate(metrics):
        ax = axes[idx]
        for i, (algo, hp) in enumerate(combos):
            g  = group_map[(algo, hp)]
            xi = groups.index(g)
            row = df[(df['algorithm']==algo)&(df['hyperparams']==hp)].iloc[0]
            for j, split in enumerate(splits):
                prefix = '' if split=='trn' else 'val_'
                mean = row[f"{prefix}{m}_mean"]
                std  = row[f"{prefix}{m}_std"]
                offset = xi + (-bar_w/2 if split=='trn' else bar_w/2)
                # 只在第一个 metric 的 trn bar 添加 legend
                label = f"{g}: {algo} {hp}" if (idx==0 and split=='trn') else None
                bar_container = ax.bar(
                    offset, mean, yerr=std,
                    width=bar_w,
                    # color=colors[i % len(colors)],
                    color=abb_color_map.get(algo),
                    alpha=(1.0 if split=='trn' else 0.5),
                    edgecolor='none',
                    label=label,
                    error_kw={'ecolor': 'black', 'capsize': 4, 'elinewidth': 1.5, 'capthick': 1},
                )
                if label:
                    # 取第一個面板作為 legend 的 handle
                    legend_handles.append(bar_container[0])
                    legend_labels.append(label)
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.set_title(m.capitalize(), fontsize=16)
        ax.set_xlabel('Groups', fontsize=14)
        # ax.set_ylabel(m.upper())
        # 不在此處畫 legend

    # 7. 第六格：顯示圖例與文字細節
    ax = axes[-1]
    ax.axis('off')
    # 在上方顯示 legend
    ax.legend(legend_handles, legend_labels, loc='center', fontsize='small', title=fingerprint_name, frameon=False)
    # # 在下方顯示文字細節
    # detail_lines = ['Group details:']
    # for (algo, hp), g in group_map.items():
    #     detail_lines.append(f"  {g}: {algo}, {hp}")
    # text = '\n'.join(detail_lines)
    # ax.text(0, 0.4, text, va='top', ha='left', family='monospace', fontsize=10)

    plt.tight_layout()
    # 8. 存檔
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved figure with legend & details to {save_path}")



def build_ml_model_pipeline(setting_dict):
    '''
    Train model for activity or AC50 prediction.
    Main pipeline to train a model with specified configuration, fingerprint, seed, and data preprocessing options.

    Parameters:
    
    '''
    print(f"=== Start Training ! ===")
    ## save setting
    setting_dir = os.path.join("..", "..", "experiments", "ml", "ml_setting")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M')
    save_setting(timestamp, setting_dict, setting_dir)

    ## unpack setting
    task_target = setting_dict["task_target"]
    data_type_map = setting_dict["data_type_map"]
    trn_type = data_type_map["trn"]
    val_type = data_type_map["val"]
    configs_file = setting_dict["configs_file"]
    fp = setting_dict["fp"]
    random_seeds = setting_dict["random_seeds_list"]
    trn_average_target = setting_dict["trn_average_target"]
    ratio_trn = setting_dict["ratio_trn"]
    standard_scaler = setting_dict["standard_scaler"]
    save_model = setting_dict["save_model"]
    model_dir = None

    ## Load model configuration
    configs_path = os.path.join("..", "..", "experiments", "ml", "ml_config", f"{configs_file}")
    config_base = os.path.splitext(os.path.basename(configs_file))[0]
    with open(f"{configs_path}", 'rb') as f:
        configurations = pickle.load(f)

    ## Train with one or more multiple seeds
    if save_model:
        model_dir = os.path.join("..", "..", "experiments", "ml", "ml_model", f"{config_base}_trn{ratio_trn}", f"trn_{trn_type}_val_{val_type}")
        os.makedirs(model_dir, exist_ok=True)
    multi_seed_report = []
    for seed in random_seeds:
        # load data
        trn, val = load_split_data(task_target=task_target, data_type_map=data_type_map,
            fp=fp, random_seed=seed, trn_average_target=trn_average_target, ratio_trn=ratio_trn)
        # tune model
        report = tune(trn_type, val_type, task_target, configurations, trn, val, fp, seed, standard_scaler, save_model, model_dir)

        # tune(task_target, configurations, trn, val, fp, random_seed, standard_scaler, save_model=None, model_name_prefix=None)
        # add average_target and trn_ratio
        report["task_target"] = task_target
        report["trn_treat"] = data_type_map["trn"]
        report["val_treat"] = data_type_map["val"]
        report["trn_average_target"] = trn_average_target
        report["trn_ratio"] = ratio_trn if ratio_trn is not None else 1.0

        multi_seed_report.append(report)
    
    print(f"=== End Training ! ===")

    ## Combine reports
    combined_df = pd.concat(multi_seed_report, ignore_index=True)
    df_read, df_plt = average_different_seeds(combined_df)
    
    # save report 
    report_dir = os.path.join("..", "..", "experiments", "ml", "ml_report", task_target)
    os.makedirs(report_dir, exist_ok=True)
    report_name = f"ml_{timestamp}_{task_target}_{fp}_{config_base}_report.csv"
    report_path = os.path.join(report_dir, report_name)
    combined_df.to_csv(report_path, index=False)

    # readable txt
    agg_name = f"ml_{timestamp}_{task_target}_{fp}_{config_base}_agg.txt"
    agg_path = os.path.join(report_dir, agg_name)
    write_readable_txt(df_read, agg_path)

    # plt
    output_path = os.path.join(report_dir, f"ml_{timestamp}_{task_target}_{fp}_{config_base}_fig.png")
    plot_metrics_grid_with_details_and_save(df_plt, output_path, fp)
