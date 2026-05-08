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

def load_split_data(task_target, trn_val_type, fp, random_seed, trn_average_target=True, ratio_trn=None):
    """
    根據任務與資料來源，讀取 trn/val 資料

    Parameters:
        task_target (str): "activity" or "ac50"
        trn_val_type (list): ["lowess", "val": "original"] or ["", ""]
        
        fp (str): fingerprint 名稱
        random_seed (int): 隨機種子
        trn_average_target (bool): 是否平均 trn replicate
        ratio_trn (float or None): 如果指定，只取部分 trn 資料

    Returns:
        tuple: (trn_df, val_df)
    """
    if task_target == "ac50":
        trn_val_type = ["", ""]

    df_split_list = []
    for i, split in enumerate(["trn", "val"]):
        data_type_subdir = trn_val_type[i]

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
    csv_path = os.path.join(setting_dir, f"ml_{task_target}_setting_2.csv")
    txt_path = os.path.join(setting_dir, f"ml_{task_target}_setting_2.txt")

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
    X = df.drop(columns=[task_target])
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

    return {
            f"{name}mae": mae, f"{name}mse": mse,
            f"{name}r2": r2, f"{name}pearson": pearson_corr,
            f"{name}spearman": spearman_corr }

def tune(trn_val_type, ratio_trn, task_target, algorithm, hp, trn, val, fp, random_seed, standard_scaler, save_model=None, model_dir=None):
    '''
    sub-pipeline of split_x_y and evaluate

    hp need follow the following format:
    configs = [
    (Lasso, [{'alpha': 0.1, 'max_iter': 1000}, {'alpha': 1.0, 'max_iter': 1000}]),
    (LinearRegression, [{'fit_intercept': True, 'n_jobs': None}, {'fit_intercept': False, 'n_jobs': None}]) ]

    '''

    trn_X, trn_y = split_x_y(df=trn, task_target= task_target)
    val_X, val_y = split_x_y(df=val, task_target= task_target)

    

    results = []
    scale_variant_models = {SVR, LinearSVR, NuSVR, KNeighborsRegressor}
    
    start_time = time.time()
    best_iteration = None
    if algorithm in scale_variant_models and standard_scaler:
        model = make_pipeline(StandardScaler(), algorithm(**hp))
    else:
        model = algorithm(**hp)

    try:
        if "early_stopping_rounds" in model.get_params():
            model.fit(trn_X, trn_y, eval_set=[(val_X, val_y)], verbose=False)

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
        ratio_trn_label = round(ratio_trn*100) if ratio_trn is not None else 100
        setting = f'{algo_name}_trn_{trn_val_type[0]}_val_{trn_val_type[1]}_trn{ratio_trn_label}p'
        filepath = os.path.join(model_dir, setting, f"{setting}_seed{random_seed}.pkl")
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
    result["task_target"] = task_target
    result["trn_treat"] = trn_val_type[0]
    result["val_treat"] = trn_val_type[1]
    result["trn_ratio"] = ratio_trn_label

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
    algorithm = setting_dict["algorithm"]
    abb_map = {RandomForestRegressor:"rf", XGBRegressor:"xgb"}
    abb = abb_map.get(algorithm)

    trn_val_types_list = setting_dict["trn_val_types_list"]
    
    # configs_file = setting_dict["configs_file"]
    fp = setting_dict["fp"]
    random_seeds = setting_dict["random_seeds_list"]
    trn_average_target = setting_dict["trn_average_target"]
    ratio_trn = setting_dict["ratio_trn"]
    standard_scaler = setting_dict["standard_scaler"]
    save_model = setting_dict["save_model"]
    model_dir = None

    configs_file = f"{abb}_{round(ratio_trn*100)}ptrn.pkl"
    print(configs_file)

    ## Load model configuration
    configs_path = os.path.join("..", "..", "experiments", "ml", "ml_config", f"{configs_file}")
    config_base = os.path.splitext(os.path.basename(configs_file))[0]
    with open(f"{configs_path}", 'rb') as f:
        hp_dict = pickle.load(f)

    ## Train with one or more multiple seeds
    if save_model:
        model_dir = os.path.join("..", "..", "experiments", "ml", "ml_model", f"{config_base}")
        os.makedirs(model_dir, exist_ok=True)
    multi_seed_report = []
    for trn_val_type in trn_val_types_list:

        for seed in random_seeds:
            hp = hp_dict[(algorithm, trn_val_type[0], trn_val_type[1], seed)]
            # load data
            trn, val = load_split_data(task_target=task_target, trn_val_type=trn_val_type,
                fp=fp, random_seed=seed, trn_average_target=trn_average_target, ratio_trn=ratio_trn)
            # tune model
            report = tune(trn_val_type, ratio_trn, task_target, algorithm, hp, trn, val, fp, seed, standard_scaler, save_model, model_dir)

            # add average_target and trn_ratio
            report["trn_average_target"] = trn_average_target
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
