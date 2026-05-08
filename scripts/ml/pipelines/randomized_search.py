import pickle, os, time, csv, json, joblib, argparse, math, sys
import pandas as pd 
import numpy as np
from datetime import datetime
import sklearn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, make_scorer
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.model_selection import BaseCrossValidator, PredefinedSplit, RandomizedSearchCV, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from xgboost import XGBRegressor
from xgboost.callback import LearningRateScheduler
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


def goodness_of_fit(df, fig_name, log_or_linear, min, max, fig_path):
    """Save a simple predicted-vs-observed scatter plot."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(df["y_true"], df["y_pred"], alpha=0.6)
    ax.plot([min, max], [min, max], color="black", linewidth=1)
    ax.set_xlim(min, max)
    ax.set_ylim(min, max)
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted")
    ax.set_title(fig_name)
    if log_or_linear == "log":
        ax.set_xscale("log")
        ax.set_yscale("log")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def pearson_corr(y_true, y_pred):
    return pearsonr(y_true, y_pred)[0]  
def spearman_corr(y_true, y_pred):
    return spearmanr(y_true, y_pred).correlation
def focused_bin_mse_neg(y_true, y_pred):
    """
    計算每個 bin 的 MSE，然後取平均
    """

    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})

    bin_edges = [-np.inf, -200, -100, -20, 20, 100, 200, np.inf]
    df["bin"] = pd.cut(df["y_true"], bins=bin_edges, include_lowest=True)

    target_bin = pd.Interval(-100, -20, closed='right')
    df_focused = df[df["bin"] == target_bin]

    if len(df_focused) == 0:
        return 0
    else:
        f_mse = mean_squared_error(df_focused["y_true"], df_focused["y_pred"])
        return -f_mse  # sklearn convention: 越大越好 → 所以取負號

def load_split_data(enter_suffix_list, task_target, data_type_map, fp, seed,  trn_average_target=True, ratio_trn=None):
    """
    根據任務與資料來源，讀取 trn/val 資料

    Parameters:
        task_target (str): "activity" or "ac50"
        data_type_map (dict): {"trn": "lowess", "val": "original"} or {"trn": "", "val": ""}
        fp (str): fingerprint 名稱
        seed (int): 隨機種子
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
    for i, split in enumerate(["trn", "val"]):
        data_type_subdir = data_type_map[split]
        
        # define filename
        if task_target == "ac50":
            prefix_split = task_target
        else:
            prefix_split = f"{data_type_subdir}_{task_target}"
        if split == "trn" and ratio_trn:
            trn_size_subdir = "different_trn_size"
            split_name = f"{prefix_split}_{fp}_{split}{ratio_trn:.0%}_seed{seed}"
        else:
            trn_size_subdir = ""
            split_name = f"{prefix_split}_{fp}_{split}_seed{seed}"
        if split == "trn" and not trn_average_target:
            split_name += "_non"
        if enter_suffix_list[i]:
            split_name += enter_suffix_list[i]

        path = os.path.join("..", "..", "data", f"splits_{task_target}", "ml", data_type_subdir, trn_size_subdir, f"{split_name}.csv")
        print(f"Loading: {path} !")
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
    csv_path = os.path.join(setting_dir, f"ml_{task_target}_setting_ver2.csv")
    txt_path = os.path.join(setting_dir, f"ml_{task_target}_setting_ver2.txt")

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


def split_x_y(df, task_target, weighting):

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    y = df[task_target]
    if weighting:
        print("weighting is used !")
        weight = df["weight"]
        X = df.drop(columns=[task_target, "weight"])
        return X, y, weight
    else:
        X = df.drop(columns=[task_target])
        return X, y


def evaluate(name, y, y_pred): # df could be trn, val, tst
    # y_pred = model.predict(X)

    mse = mean_squared_error(y, y_pred)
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

    # focused_mse
    df = pd.DataFrame({"y_true": y, "y_pred": y_pred})

    bin_edges = [-np.inf, -200, -100, -20, 20, 100, 200, np.inf]
    df["bin"] = pd.cut(df["y_true"], bins=bin_edges, include_lowest=True)

    target_bin = pd.Interval(-100, -20, closed='right')
    df_focused = df[df["bin"] == target_bin]

    if len(df_focused) == 0:
        f_mse =  0
    else:
        f_mse = mean_squared_error(df_focused["y_true"], df_focused["y_pred"])

    return {
            f"{name}mae": mae, f"{name}mse": mse,
            f"{name}r2": r2, f"{name}pearson": pearson_corr,
            f"{name}spearman": spearman_corr, f"{name}f_mse": f_mse}


def add_prefix_params(param_dict, step_name):
    """
    把所有鍵加上 pipeline step 前綴，例如 colsample_bytree → model__colsample_bytree
    """
    new_dict = {f"{step_name}__{k}": v for k, v in param_dict.items()}
    return new_dict

def remove_prefix_params(param_dict, step_name):
    """
    把 pipeline step 前綴去掉，例如 model__colsample_bytree → colsample_bytree
    """
    prefix = f"{step_name}__"
    new_dict = {
        (k[len(prefix):] if k.startswith(prefix) else k): v 
        for k, v in param_dict.items()
    }
    return new_dict

def initialize_model_object(algo_class, random_state):
    """
    接收一個 模型class, 嘗試初始化成一個 可用的模型object
    RandomForestRegressor 沒有括號是 class
    RandomForestRegressor() 加上括號是 實例 object
    """
    try:
        return algo_class(random_state=random_state)
    except TypeError:  # 不是所有模型都有 random_state
        return algo_class()

def make_lr_decay(initial_lr, decay=0.99):
    def lr_decay(iteration):
        return initial_lr * (decay ** iteration)
    return lr_decay

def setup_xgb_pipeline(pipe, fit_params, val_X, val_y, n_estimators, early_stopping_rounds, lr_decay):
    """
    為 XGBRegressor 的 Pipeline 設定初始參數與 fit_params。
    
    Parameters
    ----------
    pipe : sklearn.pipeline.Pipeline
        包含 "model" step 的 Pipeline，其中 model 是 XGBRegressor
    val_X, val_y : array-like
        驗證集，用於 early stopping
    n_estimators : int
        最大樹數量
    early_stopping_rounds : int
        early stopping 迭代次數
    
    Returns
    -------
    fit_params : dict
        可以直接傳給 pipe.fit(**fit_params)
    """
    model = pipe.named_steps["model"]
    if not isinstance(model, XGBRegressor):
        raise ValueError("Pipeline's model step is not XGBRegressor.")
    
    # 設定靜態參數
    pipe.set_params(
        model__n_estimators=n_estimators,
        model__early_stopping_rounds=early_stopping_rounds,
        model__tree_method="hist",
        model__n_jobs=1,
        model__verbosity=0,
        model__eval_metric="rmse",
    )

    # 訓練時的 fit_params
    fit_params.update({
        "model__eval_set": [(val_X, val_y)],
        "model__verbose": False,
    })

    # 
    if lr_decay:
        initial_lr = pipe.named_steps["model"].learning_rate
        fit_params.update({"model__callbacks": [LearningRateScheduler(make_lr_decay(initial_lr, decay=0.99))] })

    print(f"XGB setup: n_estimators={n_estimators}, early_stopping_rounds={early_stopping_rounds}, lr_decay: {lr_decay}")
    return fit_params


def clean_cv_results(df):
    """
    Clean and rename columns of RandomizedSearchCV / cross-validation result DataFrame.
    
    - Rename 'params' to 'hyperparams'
    - Remove 'mean_' prefix from mean columns
    - Replace 'test_' prefix with 'val_' for validation columns
    - Remove 'train_' prefix for training columns
    - Flip the sign for neg_mean_absolute_error and neg_mean_squared_error
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw cv_results_ DataFrame from RandomizedSearchCV
    
    Returns
    -------
    pd.DataFrame
        Cleaned and renamed DataFrame
    """
    # 更名為 hyperparams
    df = df.rename(columns={"params": "hyperparams"}, inplace=False)

    # df["hyperparams"] = df["hyperparams"].apply(json.dumps)  # 將 hyperparams 的型別 由 dict 轉成 JSON 字串 (雙引號)

    # Remove 'mean_' prefix
    mean_cols = [c for c in df.columns if c.startswith("mean_")]
    rename_dict = {c: c.replace("mean_", "", 1) for c in mean_cols}
    df = df.rename(columns=rename_dict)

    # 'test_' -> 'val_'
    val_cols = [c for c in df.columns if c.startswith("test_")]
    rename_dict = {c: c.replace("test_", "val_", 1) for c in val_cols}
    df = df.rename(columns=rename_dict)

    # Remove 'train_' prefix
    trn_cols = [c for c in df.columns if c.startswith("train_")]
    rename_dict = {c: c.replace("train_", "", 1) for c in trn_cols}
    df = df.rename(columns=rename_dict)

    # Flip sign for mae/mse metrics
    # "mae" ("neg_mean_absolute_error") "mse" ("neg_mean_squared_error") 需要取負號才會是真的 mae mse
    cols_to_flip = ['mae', 'val_mae', 'mse', 'val_mse', 'f_mse', 'val_f_mse']
    for col in cols_to_flip:
        if col in df.columns:
            df[col] = df[col] * -1

    return df

def tune_random_search(task_target, configurations, trn, val, fp, standard_scaler, n_iter, weighting):
    """
    因為refit 最後還會跑一次  search.fit(X_combined, y_combined) 會造成weight 長度不統一，故建議這邊用refit=False

    """


    #🔍--- 合併資料、建立 PredefinedSplit ---
    if weighting:
        trn_X, trn_y, trn_weight = split_x_y(df=trn, task_target=task_target, weighting=True)
    else:
        trn_X, trn_y = split_x_y(df=trn, task_target=task_target, weighting=None)

    val_X, val_y = split_x_y(df=val, task_target=task_target, weighting=None)  # validation 不會給weight

    X_combined = pd.concat([trn_X, val_X], axis=0).reset_index(drop=True)
    y_combined = pd.concat([pd.Series(trn_y), pd.Series(val_y)], axis=0).reset_index(drop=True)

    # 使用 PredefinedSplit 讓 RandomizedSearchCV 固定驗證集，而不做隨機切分。
    test_fold = [-1] * len(trn_X) + [0] * len(val_X) 
    ps = PredefinedSplit(test_fold=test_fold)

    #🔍--- 定義需要標準化的模型 --- 
    scale_variant_models = {SVR, LinearSVR, NuSVR, KNeighborsRegressor}

    #🔍 --- 逐模型跑 RandomizedSearchCV ---
    all_algo_results = []
    for algo_class, raw_param_dict in configurations:

        # 初始化模型: 接收一個 模型class, 嘗試初始化成一個 可用的模型object
        model = initialize_model_object(algo_class, random_state=42)

        # 統一接口為 Pipeline，因為有些需要標準化，也方便日後擴充
        if algo_class in scale_variant_models and standard_scaler:
            pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        else:
            pipe = Pipeline([("model", model)])

        # 加入參數前綴（讓 RandomizedSearchCV 能夠辨識 pipeline step）
        param_dict = add_prefix_params(raw_param_dict, step_name="model")

        # Scoring dict (數值越大越好)
        scoring = {
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "r2": "r2",
            "pearson": make_scorer(pearson_corr),
            "spearman": make_scorer(spearman_corr),
            "f_mse": make_scorer(focused_bin_mse_neg)  # f_mse: focused_mse
        }

        # 建立 RandomizedSearchCV
        search = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dict,
            n_iter=n_iter,
            scoring=scoring,
            refit=False, 
            cv=ps,
            random_state=42,
            verbose=2,
            n_jobs=1,              
            return_train_score=True,
        )
        
        fit_params = {}

        # weighting
        if weighting:
            fit_params.update({"model__sample_weight": trn_weight})
            

        if isinstance(model, XGBRegressor):
            fit_params = setup_xgb_pipeline(pipe, fit_params, val_X, val_y, n_estimators=1000, early_stopping_rounds=50, lr_decay=False)  # 沒weighting 時，30
        # fit
        search.fit(X_combined, y_combined, **fit_params)

        #  取出 CV detailed info
        cv_res = pd.DataFrame(search.cv_results_)
        cv_res["algorithm"] = algo_class.__name__
        cv_res["algorithm_class"] = algo_class
        all_algo_results.append(cv_res)

    #🔍 ---合併所有模型的結果 並更改colnames ---
    all_results_df = pd.concat(all_algo_results, ignore_index=True)
    wanted = [
            "mean_train_mae", "mean_test_mae",
            "mean_train_mse", "mean_test_mse",
            "mean_train_r2", "mean_test_r2",
            "mean_train_pearson", "mean_test_pearson",
            "mean_train_spearman", "mean_test_spearman",
            "mean_train_f_mse", "mean_test_f_mse",
            "algorithm_class", "algorithm", "params", "mean_fit_time",
        ]
    all_results_df = all_results_df[wanted].copy()
    # 去掉前綴
    all_results_df["params"] = all_results_df["params"].apply(lambda d: remove_prefix_params(d, "model"))
    # rename the columns
    all_results_df = clean_cv_results(all_results_df)
  
    return all_results_df

def tune(timestamp, task_target, algo_class, hyperparams, trn, val, 
            fp, seed, standard_scaler, weighting, model_select_criteria, save_model=None, model_dir=None):
    '''
    sub-pipeline of split_x_y and evaluate

    hp need follow the following format:
    configs = [
    (Lasso, [{'alpha': 0.1, 'max_iter': 1000}, {'alpha': 1.0, 'max_iter': 1000}]),
    (LinearRegression, [{'fit_intercept': True, 'n_jobs': None}, {'fit_intercept': False, 'n_jobs': None}]) ]

    '''

    if weighting:
        trn_X, trn_y, trn_weight = split_x_y(df=trn, task_target=task_target, weighting=True)
    else:
        trn_X, trn_y = split_x_y(df=trn, task_target=task_target, weighting=None)

    val_X, val_y = split_x_y(df=val, task_target=task_target, weighting=None)  # validation 不會給weight


    
    #🔍--- 定義需要標準化的模型 --- 
    scale_variant_models = {SVR, LinearSVR, NuSVR, KNeighborsRegressor}

    # 初始化模型: 接收一個 模型class, 嘗試初始化成一個 可用的模型object
    model = initialize_model_object(algo_class, random_state=42)

    # 統一接口為 Pipeline，因為有些需要標準化，也方便日後擴充
    if algo_class in scale_variant_models and standard_scaler:
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    else:
        pipe = Pipeline([("model", model)])

    # 加入參數前綴（讓 RandomizedSearchCV 能夠辨識 pipeline step）
    param_dict = add_prefix_params(hyperparams, step_name="model")

    # 初始化model
    pipe.set_params(**param_dict)

    # 列出fit 時的不同情況
    fit_params = {}

    # weighting
    if weighting:
        fit_params.update({"model__sample_weight": trn_weight})

    if isinstance(model, XGBRegressor):
        # 在 sklearn 的設計裡，set_params 是可疊加的，後面的會 覆蓋同名參數
        fit_params = setup_xgb_pipeline(pipe, fit_params, val_X, val_y, n_estimators=1000, early_stopping_rounds=50, lr_decay=False)

    # fit
    pipe.fit(trn_X, trn_y, **fit_params)

    # 是否存訓練好的 model ，包含 fitted parameters，這邊命名的方式改為用timestamp，隨著訓練的模式越來越多，用演算法 訓練集大小已經無法負荷
    if save_model:
        filepath = os.path.join(model_dir, timestamp, f"{algo_class.__name__}",  f"{timestamp}_{algo_class.__name__}_{model_select_criteria}_seed{seed}.pkl")
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(pipe, filepath)

    # evaluate    
    trn_y_pred = pipe.predict(trn_X)
    trn_result_dict = evaluate("", trn_y, trn_y_pred)
    trn_true_pred = pd.DataFrame({"y_true": trn_y, "y_pred": trn_y_pred})
    
    val_y_pred = pipe.predict(val_X)
    val_result_dict = evaluate("val_", val_y, val_y_pred)
    val_true_pred = pd.DataFrame({"y_true": val_y, "y_pred": val_y_pred})

    result_dict = {**trn_result_dict, **val_result_dict}

    # record best_iteration = None
    best_iteration = None
    model_in_pipe = pipe.named_steps["model"]
    if hasattr(model_in_pipe, "best_iteration"):
        best_iteration = model_in_pipe.best_iteration
        print(f"best_iteration: {best_iteration}")

    # add other info
    other_info = {"seed": seed, "algorithm": algo_class.__name__, "hyperparams": hyperparams, "best_iteration": best_iteration}
    result_dict.update(other_info)
    df_result = pd.DataFrame([result_dict])
    # 去掉 前綴
    df_result["hyperparams"] = df_result["hyperparams"].apply(lambda d: remove_prefix_params(d, "model"))
    
    return df_result, trn_true_pred, val_true_pred

def random_search_subpipeline(
    timestamp,
    setting_dict,
    enter_suffix_list,
    task_target,
    trn_val_data_type,
    random_search_config_file,
    fp,
    seeds_list,
    trn_average_target,
    ratio_trn,
    standard_scaler,
    n_iter,
    weighting 
    ):
    
    print(f"=== Start Random Searching ! ===")
    #--- save setting---
    setting_dir = os.path.join("..", "..", "experiments", "ml", "ml_setting")
    save_setting(timestamp, setting_dict, setting_dir)

    #--- Load model configuration---
    config_file_path = os.path.join("..", "..", "experiments", "ml", "ml_config", f"{random_search_config_file}")
    config_filename_base = os.path.splitext(os.path.basename(random_search_config_file))[0]
    with open(f"{config_file_path}", 'rb') as f:
        model_configs = pickle.load(f)

    #--- Train with one or more multiple seeds
    all_results_multi_seeds = []
    for seed in seeds_list:
        print(f"random search seed: {seed}")

        # load data
        trn, val = load_split_data(enter_suffix_list=enter_suffix_list, task_target=task_target, data_type_map=trn_val_data_type,
            fp=fp, seed=seed, trn_average_target=trn_average_target, ratio_trn=ratio_trn)
        # random_search
        all_results_df = tune_random_search(task_target, model_configs, trn, val, fp, standard_scaler, n_iter, weighting)
        # add other info
        all_results_df["seed"] = seed

        all_results_multi_seeds.append(all_results_df)

    combined_df = pd.concat(all_results_multi_seeds, ignore_index=True)

    #--- add other info
    combined_df["task_target"] = task_target
    combined_df["fingerprint"] = fp
    combined_df["trn_treat"] = trn_val_data_type["trn"]
    combined_df["val_treat"] = trn_val_data_type["val"]
    combined_df["trn_average_target"] = trn_average_target
    combined_df["trn_ratio"] = ratio_trn if ratio_trn is not None else 1.0
    combined_df["enter_suffix_list"] = [enter_suffix_list] * len(combined_df)
    combined_df["weighting"] = weighting

    print(f"=== End Random Searching ! ===")

    #--- save detail
    combined_df_export = combined_df.copy() 

    report_path = os.path.join("..", "..", "experiments", "ml", "ml_report", task_target, 
        f"ml_{timestamp}_{task_target}_{fp}_random_search_detailed.csv")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    # 將 hyperparams 的型別 由 dict 轉成 JSON 字串 (雙引號)
    combined_df_export["hyperparams"] = combined_df_export["hyperparams"].apply(json.dumps)  

    combined_df_export = combined_df_export.drop(columns=["algorithm_class"])

    combined_df_export.to_csv(report_path, index=False)
    print(f"Saved detail random_search data to {report_path}")

    return combined_df  # 保留沒有轉成 JSON 字串

def metric_calculation(name, df):

    mae = np.mean(np.abs(df["y_true"]- df["y_pred"]))
    mse = np.mean((df["y_true"]- df["y_pred"]) ** 2)

    if len(df) > 1:  # 至少要兩個點才能算相關
        r2 = r2_score(df["y_true"], df["y_pred"])
        pearson, _ = pearsonr(df["y_true"], df["y_pred"])
        spearman, _ = spearmanr(df["y_true"], df["y_pred"])
    else:
        r2, pearson, spearman = np.nan, np.nan, np.nan

    return {"n": len(df), f"{name}mae":mae, f"{name}mse":mse, f"{name}r2": r2, f"{name}pearson": pearson, f"{name}spearman":spearman}

def stratified_eval(name, df_y_true_pred, bin_edges):
    """
    依據 y_true 的自訂區間 (bin_edges) 分段，
    繪製 y_pred 的盒鬚圖，並計算每個 bin 的 R² 與 Pearson。

    Parameters
    ----------
    y_true : array-like
        真實值
    y_pred : array-like
        預測值
    bin_edges : list
        自訂區間，例如 [0, 10, 30, 100]
    """
    

    # 建立 bin
    bin_labels = [f"[{bin_edges[i]},{bin_edges[i+1]})" for i in range(len(bin_edges)-1)]
    df_y_true_pred["bin"] = pd.cut(df_y_true_pred["y_true"], bins=bin_edges, labels=bin_labels, include_lowest=True)

    # 計算每個 bin 的 metric 
    stats_ = {}
    for b in df_y_true_pred["bin"].cat.categories:
        sub = df_y_true_pred[df_y_true_pred["bin"] == b]

        stats_[b] = metric_calculation(name, sub)
    df_metric = pd.DataFrame(stats_)

    total = {}
    total["total"]= metric_calculation(name, df_y_true_pred)
    df_total = pd.DataFrame(total)

    df_combined = pd.concat([df_metric, df_total], axis=1).T.reset_index().rename(columns={"index": "bin"})

    return df_combined, df_y_true_pred

def tune_given_params_subpipeline(
    timestamp,
    enter_suffix_list,
    task_target,
    trn_val_data_type,
    config_dict,
    model_select_criteria,  # 2025_12_19 加
    fp,
    trn_average_target,
    ratio_trn,
    standard_scaler,
    weighting
    ):

    '''
    config_dict = {
    (SVR, 42): {"C": 1, "epsilon": 0.01, "gamma": "scale"},
    (RandomForest, 1): {"n_estimators": 200, "max_depth": 10} }

    '''
    print(f"=== Start Tuning given config ! ===")
    print(f"===  model_select_criteria: {model_select_criteria} ===")

    #--- save setting---
    # setting_dir = os.path.join("..", "..", "experiments", "ml", "ml_setting")
    # save_setting(timestamp, setting_dict, setting_dir)

    report_dir = os.path.join("..", "..", "experiments", "ml", "ml_report", task_target)
    os.makedirs(report_dir, exist_ok=True)


    all_results = []
    for (algo_class, seed), hyperparams in config_dict.items():

        print(f"== Training {algo_class.__name__} with seed={seed} ==")
        print("Hyperparams:", hyperparams)

        # load data
        trn, val = load_split_data(enter_suffix_list=enter_suffix_list, task_target=task_target, data_type_map=trn_val_data_type,
            fp=fp, seed=seed, trn_average_target=trn_average_target, ratio_trn=ratio_trn)

        # tune 
        model_dir = os.path.join("..", "..", "experiments", "ml", "ml_fitted_model")
        os.makedirs(model_dir, exist_ok=True)
        df_result, df_trn_true_pred, df_val_true_pred = tune(timestamp, task_target, algo_class, hyperparams, trn, val, fp, seed, standard_scaler, weighting, model_select_criteria, save_model=True, model_dir=model_dir)
        all_results.append(df_result)

        # export true_pred table for trn and val
        trn_path = os.path.join(report_dir, f"ml_{timestamp}_best_{model_select_criteria}_fitted_trn_true_pred_seed{seed}.csv")
        df_trn_true_pred.to_csv(trn_path, index=False)
        val_path = os.path.join(report_dir, f"ml_{timestamp}_best_{model_select_criteria}_fitted_val_true_pred_seed{seed}.csv")
        df_val_true_pred.to_csv(val_path, index=False)

        # export Gof plot visulization
        trn_gof_path = os.path.join(report_dir, f"ml_{timestamp}_best_{model_select_criteria}_fitted_trn_Gof_seed{seed}.png")
        goodness_of_fit(df=df_trn_true_pred, fig_name=f"{timestamp}_best_{model_select_criteria}_fitted_trn", log_or_linear="linear", min=-150, max=150, fig_path=trn_gof_path)
        val_gof_path = os.path.join(report_dir, f"ml_{timestamp}_best_{model_select_criteria}_fitted_val_Gof_seed{seed}.png")
        goodness_of_fit(df=df_val_true_pred, fig_name=f"{timestamp}_best_{model_select_criteria}_fitted_val", log_or_linear="linear", min=-150, max=150, fig_path=val_gof_path)

        # show the stratified_metric
        bin_edges = [-np.inf, -200, -100, -20, 20, 100, 200, np.inf]
        trn_stratified, _ = stratified_eval("", df_trn_true_pred, bin_edges)
        val_stratified, _ = stratified_eval("val_", df_val_true_pred, bin_edges)

        df_stratified_metrics = pd.concat([trn_stratified, val_stratified.drop(columns=['bin'])], axis=1)
        stratified_metrics_path = os.path.join(report_dir, f"ml_{timestamp}_best_{model_select_criteria}_fitted_stratified_metrics_seed{seed}.txt")
        with open(stratified_metrics_path, "w", encoding="utf-8") as f:
            f.write(df_stratified_metrics.to_string(index=False))  


    df_all_results = pd.concat(all_results)


    # add other info 
    df_all_results["task_target"] = task_target
    df_all_results["fingerprint"] = fp
    df_all_results["trn_treat"] = trn_val_data_type["trn"]
    df_all_results["val_treat"] = trn_val_data_type["val"]
    df_all_results["trn_average_target"] = trn_average_target
    df_all_results["trn_ratio"] = ratio_trn if ratio_trn is not None else 1.0
    df_all_results["enter_suffix_list"] = [enter_suffix_list] * len(df_all_results)
    df_all_results["weighting"] = weighting
    df_all_results["model_select_criteria"] = model_select_criteria

    print(f"=== End Tuning given config ! ===")

    #--- save csv
    df_all_results_export = df_all_results.copy()
    report_path = os.path.join(report_dir, f"ml_{timestamp}_best_{model_select_criteria}_fitted_results_all_seeds.csv")

    df_all_results_export["hyperparams"] = df_all_results_export["hyperparams"].apply(json.dumps)  
    df_all_results_export.to_csv(report_path, index=False)
    print(f"Saved given params fitted results to {report_path}")

    return df_all_results

    #--- calculate average over different seeds and save readable txt

def train_ml_model_pipeline(setting_dict):
    '''
    Train model for activity or AC50 prediction.
    Main pipeline to train a model with specified configuration, fingerprint, seed, and data preprocessing options.

    Parameters:
    
    '''

    timestamp = datetime.now().strftime('%Y%m%d_%H%M')

    #--- unpack setting---
    enter_suffix_list = setting_dict.get("enter_suffix_list")
    task_target = setting_dict.get("task_target")
    trn_val_data_type = setting_dict.get("data_type_map")
    random_search_config_file = setting_dict.get("configs_file")
    fp = setting_dict.get("fp")
    seeds_list = setting_dict.get("random_seeds_list")
    trn_average_target = setting_dict.get("trn_average_target")
    ratio_trn = setting_dict.get("ratio_trn")
    standard_scaler = setting_dict.get("standard_scaler")
    n_iter = setting_dict.get("n_iter")
    weighting = setting_dict.get("weighting")
    model_select_criteria = setting_dict.get("model_select_criteria")
    

    trn_type = trn_val_data_type["trn"]
    val_type = trn_val_data_type["val"]

    #--- random search

    random_search_result_df = random_search_subpipeline(
        timestamp=timestamp,
        setting_dict=setting_dict,
        enter_suffix_list=enter_suffix_list,
        task_target=task_target,
        trn_val_data_type=trn_val_data_type,
        random_search_config_file=random_search_config_file,
        fp=fp,
        seeds_list=seeds_list,
        trn_average_target=trn_average_target,
        ratio_trn=ratio_trn,
        standard_scaler=standard_scaler,
        n_iter=n_iter,
        weighting=weighting
    )

    #--- provide best hyperparameter combination 

    if model_select_criteria == "[-100, -20]valmse":
        select_order = ["val_f_mse", "val_mse", "val_pearson", "val_r2"]
        ascending = [True, True, False, False]

    elif model_select_criteria == "totalvalmse":
        select_order = ["val_mse", "val_pearson", "val_r2"]
        ascending = [True, False, False]

    best_rows = []
    for (algo, seed), group in random_search_result_df.groupby(["algorithm", "seed"]):  
        best_row = group.sort_values(
            by=select_order, 
            ascending=ascending
        ).iloc[0]
        best_rows.append(best_row)
    best_multi_seed_df = pd.DataFrame(best_rows).reset_index(drop=True)

    # --- prepare for tune_given_params_subpipeline
    best_config_dict = {}
    for seed in best_multi_seed_df["seed"].unique():

        best_per_seed = best_multi_seed_df[best_multi_seed_df["seed"] == seed]
        algo_class = best_per_seed["algorithm_class"].iloc[0]
        hyperparams = best_per_seed["hyperparams"].iloc[0]

        best_config_dict[(algo_class, seed)] = hyperparams

    #--- refit 表現最好的 
    tune_given_params_subpipeline(
        timestamp=timestamp,
        enter_suffix_list=enter_suffix_list,
        task_target=task_target,
        trn_val_data_type=trn_val_data_type,
        config_dict=best_config_dict,
        model_select_criteria=model_select_criteria,
        fp=fp,
        trn_average_target=trn_average_target,
        ratio_trn=ratio_trn,
        standard_scaler=standard_scaler,
        weighting=weighting
    )


def backup_fit_best_hp_pipeline(setting_dict):
    '''
    Train model for activity or AC50 prediction.
    Main pipeline to train a model with specified configuration, fingerprint, seed, and data preprocessing options.

    Parameters:
    
    '''
    

    #--- unpack setting---
    enter_suffix_list = setting_dict.get("enter_suffix_list")
    task_target = setting_dict.get("task_target")
    trn_val_data_type = setting_dict.get("data_type_map")
    fp = setting_dict.get("fp")
    seeds_list = setting_dict.get("random_seeds_list")
    trn_average_target = setting_dict.get("trn_average_target")
    ratio_trn = setting_dict.get("ratio_trn")
    standard_scaler = setting_dict.get("standard_scaler")
    weighting = setting_dict.get("weighting")
    df_detail_filename = setting_dict.get("detail_filename")
    timestamp = setting_dict.get("timestamp")
    model_select_criteria = setting_dict.get("model_select_criteria")

    df_detail_path = os.path.join("..", "..", "experiments", "ml", "ml_report", task_target, df_detail_filename)
     
    trn_type = trn_val_data_type["trn"]
    val_type = trn_val_data_type["val"]

    #--- import random search csv

    random_search_result_df = pd.read_csv(df_detail_path)

    # 將 hyperparams 從JSON 轉成 dict
    random_search_result_df["hyperparams"] = random_search_result_df["hyperparams"].apply(json.loads)

    #--- provide best hyperparameter combination 

    if model_select_criteria == "[-100, -20]valmse":
        select_order = ["val_f_mse", "val_mse", "val_pearson", "val_r2"]
        ascending = [True, True, False, False]

    elif model_select_criteria == "totalvalmse":
        select_order = ["val_mse", "val_pearson", "val_r2"]
        ascending = [True, False, False]

    best_rows = []
    for (algo, seed), group in random_search_result_df.groupby(["algorithm", "seed"]):  
        best_row = group.sort_values(
            by=select_order, 
            ascending=ascending
        ).iloc[0]
        best_rows.append(best_row)
    best_multi_seed_df = pd.DataFrame(best_rows).reset_index(drop=True)

    # --- prepare for tune_given_params_subpipeline

    ALGORITHM_REGISTRY = {
        "RandomForestRegressor": RandomForestRegressor,
        "SVR": SVR,
        "XGBRegressor": XGBRegressor }

    best_config_dict = {}
    for seed in best_multi_seed_df["seed"].unique():

        best_per_seed = best_multi_seed_df[best_multi_seed_df["seed"] == seed]
        algo_name = best_per_seed["algorithm"].iloc[0]
        algo_class = ALGORITHM_REGISTRY[algo_name]
        hyperparams = best_per_seed["hyperparams"].iloc[0]

        best_config_dict[(algo_class, seed)] = hyperparams

    #--- refit 表現最好的 
    tune_given_params_subpipeline(
        timestamp=timestamp,
        enter_suffix_list=enter_suffix_list,
        task_target=task_target,
        trn_val_data_type=trn_val_data_type,
        config_dict=best_config_dict,
        model_select_criteria=model_select_criteria,
        fp=fp,
        trn_average_target=trn_average_target,
        ratio_trn=ratio_trn,
        standard_scaler=standard_scaler,
        weighting=weighting
    )
