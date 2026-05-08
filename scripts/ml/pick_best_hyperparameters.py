import argparse
import ast
from pathlib import Path
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from xgboost import XGBRegressor
from scipy.stats import uniform, randint
import pickle, os
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALGORITHM_REGISTRY = {
    "Lasso": Lasso,
    "LinearRegression": LinearRegression,
    "Ridge": Ridge,
    "SVR": SVR,
    "LinearSVR": LinearSVR,
    "NuSVR": NuSVR,
    "KNeighborsRegressor": KNeighborsRegressor,
    "GradientBoostingRegressor": GradientBoostingRegressor,
    "RandomForestRegressor": RandomForestRegressor,
    "XGBRegressor": XGBRegressor,
}

def select_keyword_concat(folder_path, keyword):
    files = os.listdir(folder_path)
    keyword_csv_files = [
        f for f in files
        if keyword.lower() in f.lower() and f.lower().endswith('.csv')
    ]

    result_list = []
    for file in keyword_csv_files:
        path = os.path.join(folder_path, file)
        df = pd.read_csv(path)
        result_list.append(df)
    
    df_concated = pd.concat(result_list).reset_index(drop=True)

    return df_concated


def record_best_hp(df, filter_rule):
    condition1 = df['trn_treat'] == filter_rule[0]
    condition2 = df['val_treat'] == filter_rule[1]
    condition3 = df['seed'] == filter_rule[2]
    condition4 = df['algorithm'] == filter_rule[3]
    condition5 = df['trn_ratio'] == filter_rule[4]
    df_selected = df.loc[condition1 & condition2 & condition3 & condition4 & condition5].sort_values(by=["val_mse", "val_pearson", "val_r2"], ascending=[True, False, False])
    return df_selected.head(1)

def concat_best_hp(df, trn_type, val_type, algorithm, trn_ratio):
    df_best_list = []
    for seed in range(5):
        df_best = record_best_hp(df, [trn_type, val_type, seed, algorithm, trn_ratio])
        df_best_list.append(df_best)
    return pd.concat(df_best_list)


def str_to_dict(s):
    return ast.literal_eval(s) if isinstance(s, str) else s

def clean_hyperparams(row, prefix="model__", seed_value=42):
    # 1. 先把 hyperparams 轉 dict 並移除前綴
    hp = str_to_dict(row['hyperparams'])
    hp_clean = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in hp.items()}
    
    # 2. 加入 random_state
    hp_clean['random_state'] = seed_value
    
    # 3. 如果是 XGBRegressor，加額外參數
    if row['algorithm'] == 'XGBRegressor':
        hp_clean['n_estimators'] = 1000
        hp_clean['early_stopping_rounds'] = 30
    return hp_clean

def find_best_hp_pipeline(folder_path, keyword, algorithm, trn_ratio):
    all_best_df_list = []
    for trn_type in ["original", "lowess"]:
        for val_type in ["original", "lowess"]:
            df_concated = select_keyword_concat(folder_path, keyword) 
            df_one_condition = concat_best_hp(df_concated, trn_type, val_type, algorithm, trn_ratio)
            all_best_df_list.append(df_one_condition)

    all_best_df = pd.concat(all_best_df_list)
    all_best_df['hyperparams'] = all_best_df.apply(clean_hyperparams, axis=1)
    return all_best_df[['trn_treat', 'val_treat','trn_ratio', 'seed', 'algorithm','hyperparams']]

def save_pkl(df, pkl_name):
    hp_dict = {}
    for _, row in df.iterrows():
        key = (
            ALGORITHM_REGISTRY[row["algorithm"]],
            row["trn_treat"],
            row["val_treat"],
            row["seed"],
        )
        hyperparams = ast.literal_eval(row["hyperparams"]) if isinstance(row["hyperparams"], str) else row["hyperparams"]
        hp_dict[key] = hyperparams

    pkl_path = PROJECT_ROOT / "experiments" / "ml" / "ml_config" / f"{pkl_name}.pkl"
    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pkl_path, "wb") as f:
        pickle.dump(hp_dict, f)

def pipeline(keyword, algorithm, trn_ratio):
    folder_path = PROJECT_ROOT / "experiments" / "ml" / "ml_report" / "activity"
    df = find_best_hp_pipeline(folder_path, keyword, algorithm, trn_ratio)

    print(df[["trn_treat", "val_treat", "algorithm", "trn_ratio"]])

    abb_map = {"RandomForestRegressor":"rf", "XGBRegressor":"xgb"}
    abb = abb_map.get(algorithm)

    save_pkl(df, f"{abb}_{round(trn_ratio*100)}ptrn")

def parse_args():
    parser = argparse.ArgumentParser(description="Select and save best ML hyperparameters.")
    parser.add_argument("--keyword", default="random_search")
    parser.add_argument("--algorithm", choices=sorted(ALGORITHM_REGISTRY), default="RandomForestRegressor")
    parser.add_argument("--trn-ratio", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pipeline(keyword=args.keyword, algorithm=args.algorithm, trn_ratio=args.trn_ratio)

# XGBRegressor, RandomForestRegressor
# 0.1 0.5 1
