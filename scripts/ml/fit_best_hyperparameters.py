from pathlib import Path
import sys

from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.svm import SVR, LinearSVR, NuSVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ml.pipelines.fit_best_hyperparameters import build_ml_model_pipeline



setting_dict = {
    "task_target": "activity", 
    "algorithm": XGBRegressor,  #  RandomForestRegressor, XGBRegressor
    "trn_average_target": True,
    "trn_val_types_list": [["original", "lowess"]],
    "fp": "ECFP6_2048",   # "ECFP6_2048", ECFP4_2048, CDKextended
    "random_seeds_list": [0, 1, 2, 3, 4],
    "ratio_trn": 0.1, # 0.1, None
    "standard_scaler": False,
    "save_model": True,
    }

if __name__ == "__main__":
    build_ml_model_pipeline(setting_dict)
