import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.interpolate import UnivariateSpline, interp1d
import os
from os import remove
import uuid
import glob
import shutil
import rdkit
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

try:
    from padelpy import padeldescriptor
except ImportError:
    padeldescriptor = None


#--- stage 1 - preprocessing and split: gcn 跟ml是一樣的

def load_data_AID_588834(filepath: str)-> pd.DataFrame:
    """
    Load CSV data from the given filepath, skipping index 1-5 (retaining header at index 0).
    Equivalent to using df.iloc[5:] after loading.

    Parameters:
        filepath (str): Path to the CSV file.
    Returns:
        pd.DataFrame: Loaded dataframe.
    """
    df = pd.read_csv(f"{filepath}", skiprows=range(1, 6))
    df = df.copy()

    # shorten the colnames
    df.columns = df.columns.str.replace('Activity at ', '').str.replace(' uM', '')
    df = df.rename(columns={"PUBCHEM_EXT_DATASOURCE_SMILES": "SMILES"}) # avoid inplace=True

    # select_activity_columns
    selected_cols = ['0.0001000000', '0.0003000000',
       '0.0006116734', '0.00133', '0.00297', '0.00673', '0.015', '0.033',
       '0.075', '0.167', '0.369', '0.412', '0.836', '1.842', '2.061', '4.179',
       '9.216', '20.61', '46.08', '92.17']
    # selected_fit_ac50 = ['Fit_LogAC50', 'Fit_R2', 'Excluded_Points']

    df = df[['SMILES'] + selected_cols]

    return df

def filter_data(df)-> pd.DataFrame:
    df = df.copy()

    # delete [NH4+].[NH4+].F[Si-2](F)(F)(F)(F)F beacuse it cannot be converted into SMILEs
    df = df[df["SMILES"] != "[NH4+].[NH4+].F[Si-2](F)(F)(F)(F)F"]

    # If missing value in the SMILES, delete
    df = df.dropna(subset=['SMILES'])

    return df


def lowess_transform(row, conc_list):
    """
    Return lowess smoothed data (x_fit, y_fit) from concentration-activity row
    """
    df_long = row[conc_list].T.reset_index()
    df_long.columns = ['concentration', 'activity']
    df_long['concentration'] = pd.to_numeric(df_long['concentration'], errors='coerce')
    df_long['activity'] = pd.to_numeric(df_long['activity'], errors='coerce')
    df_long = df_long.dropna(subset=['activity'])

    x = np.log10(df_long['concentration'] / 1e6)
    y = df_long['activity'] / 100.0
    lowess_fit = lowess(y, x, frac=0.5, return_sorted=True)
    x_fit, y_fit = lowess_fit[:, 0], lowess_fit[:, 1]

    return x_fit, y_fit, row['SMILES']

def lowess_replace(x_fit, y_fit, smiles)-> pd.DataFrame:
    lowess_row = {'': 10**x_fit*1e6, 'activity_lowess': y_fit*100}
    df_lowess_row = pd.DataFrame(lowess_row)

    df_out = df_lowess_row.set_index('').T.reset_index(drop=True)
    df_out.insert(0, 'SMILES', smiles)

    return df_out

def fit_log_ac50_from_lowess(x_fit, y_fit):
    """
    Given lowess result, return log_ac50, r2, and fitting success
    """
    def find_root(xi, yi, target=0.5):
        idx = np.where(np.diff(np.sign(yi - target)))[0]
        if idx.size == 0:
            return np.log10(1e3 / 1e6)
        i = idx[0]
        x1, x2 = xi[i], xi[i + 1]
        y1, y2 = yi[i], yi[i + 1]
        return x1 + (target - y1) * (x2 - x1) / (y2 - y1)

    # evalaute r2
    f_interp = interp1d(x_fit, y_fit, kind='linear', fill_value='extrapolate')
    y_pred = f_interp(x_fit)
    r2 = r2_score(y_fit, y_pred)

    log_ac50_neg = find_root(x_fit, y_fit, target=-0.5)
    fit_success = log_ac50_neg is not None

    return log_ac50_neg, r2, fit_success


def split_data(df, seed:int) -> tuple:
    
    com_unique = df['SMILES'].drop_duplicates().tolist()

    # split trn val tst at 8:1:1 on com_unique
    trn_unique, val_tst_unique = train_test_split(com_unique, test_size=0.2, random_state=seed)
    val_unique, tst_unique = train_test_split(val_tst_unique, test_size=0.5, random_state=seed)

    # apply to real df
    trn = df[df['SMILES'].isin(trn_unique)]
    val = df[df['SMILES'].isin(val_unique)]
    tst = df[df['SMILES'].isin(tst_unique)]

    # check there is no overlap among trn, val,tst
    assert set(trn['SMILES']).isdisjoint(val['SMILES']), "trn 與 val 有重複 SMILES！"
    assert set(trn['SMILES']).isdisjoint(tst['SMILES']), "trn 與 tst 有重複 SMILES！"
    assert set(val['SMILES']).isdisjoint(tst['SMILES']), "val 與 tst 有重複 SMILES！"

    return trn, val, tst


def prepare_splits_for_original_activity(filepath, seed):

    """
    sub-pipeline for stage 1!
    Complete first stage preprocessing pipeline for hERG dataset:
    Load, clean, and split.

    Parameters:
        filepath (str): Path to the CSV file.
        seed (int): Random seed for reproducible splitting.

    Returns:
        tuple: (train, validation, test) DataFrames.
    """

    df = load_data_AID_588834(filepath)
    df = filter_data(df)
    trn, val, tst = split_data(df, seed)

    return trn, val, tst

def prepare_splits_for_lowess_activity(filepath, seed):
    """
    sub-pipeline for stage 1!
    """

    df = load_data_AID_588834(filepath)
    df = filter_data(df)

    row_replaced_list = []
    for _, row in df.iterrows():
        x_fit, y_fit, smiles = lowess_transform(row, conc_list=df.columns[1:])
        row_replaced = lowess_replace(x_fit, y_fit, smiles)
        row_replaced_list.append(row_replaced)
    df_lowess = pd.concat(row_replaced_list, axis=0).reset_index(drop=True)
    df_lowess.columns = df_lowess.columns.map(str) # 統一columns name type 為str

    trn, val, tst = split_data(df_lowess, seed)

    return trn, val, tst

def prepare_splits_for_ac50(filepath, seed):
    """
    sub-pipeline for stage 1!
    """
    df = load_data_AID_588834(filepath)
    df = filter_data(df)

    ac50_results = []
    for _, row in df.iterrows():
        x_fit, y_fit, smiles = lowess_transform(row, conc_list=df.columns[1:])
        log_ac50_neg, r2, success = fit_log_ac50_from_lowess(x_fit, y_fit)

        ac50_results.append({
        "SMILES": smiles,
        "log_ac50_neg": log_ac50_neg,
        "r2_lowess": r2,
        "fit_success": success})
    df_ac50 = pd.DataFrame(ac50_results)

    trn, val, tst = split_data(df_ac50, seed)

    return trn, val, tst

#--- stage 2 - feature_generating for splits: only for ml ， gcn 不需要
def get_padel_fingerprint_mapping()-> dict:
    """
    掃描 fingerprint_types 資料夾並建立 fingerprint 名稱與 XML 檔案的對應表。
    """
    xml_files = glob.glob("../resources/padelpy_fingerprint_types/*.xml")
    xml_files.sort()
    FP_list = ['AtomPairs2DCount', 'AtomPairs2D', 'EState', 'CDKextended',
               'CDK', 'CDKgraphonly', 'KlekotaRothCount', 'KlekotaRoth',
               'MACCS', 'PubChem', 'SubstructureCount', 'Substructure']
    fp_mapping = dict(zip(FP_list, xml_files))
    return fp_mapping

def generate_padel_fingerprint(df, fingerprint):
    '''
    sub-pipeline
    '''
    if padeldescriptor is None:
        raise ImportError("padelpy is required for PaDEL fingerprints. Install padelpy first.")

    df = df.copy()
    smiles = df['SMILES'].tolist()
    
    fp_mapping = get_padel_fingerprint_mapping()
    fingerprint_descriptortypes = fp_mapping[fingerprint]

    uid = uuid.uuid4().hex[:8]
    tem_log_folder = "padeldescriptor_log"
    os.makedirs(tem_log_folder, exist_ok=True)

    smi_file = os.path.join(tem_log_folder, f'only_smile_{uid}.smi')
    csv_file = os.path.join(tem_log_folder, f'feature_{uid}.csv')

    with open(smi_file, mode='w') as out:
        for row in smiles:
            out.write(f"{row}\n")

    padeldescriptor(mol_dir=smi_file,
            d_file=csv_file,
            descriptortypes= fingerprint_descriptortypes,
            detectaromaticity=True,
            standardizenitro=True,
            standardizetautomers=True,
            threads=2,
            removesalt=True,
            log=True, # 建議設定True，避免有些結構算不出來而使得程式停下
            fingerprints=True)

    feature = pd.read_csv(csv_file).iloc[:, 1:]
    output = pd.concat([feature, df.reset_index(drop=True)], axis=1)
    
    # remove unnessary files
    shutil.rmtree(tem_log_folder)
    return output

def generate_rdkit_ecfp(df, radius, fpSize):

    df = df.copy() 
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fpSize, includeChirality=True, atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen())

    def _smiles_to_ecfp(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol == None:
            print(f"Invalid SMILES skipped: {smiles}")
            return None
        else:
            ecfp = mfpgen.GetFingerprintAsNumPy(mol)
            return ecfp

    col_base = f"ECFP{radius*2}"
    df[col_base] = df['SMILES'].apply(_smiles_to_ecfp)


    ecfp_df = pd.DataFrame(
        df[col_base].tolist(),          
        index=df.index,        
        columns=[f"{col_base}_{i}" for i in range(1, fpSize+1)]  )

    df_output = pd.concat([ecfp_df, df.drop(columns=[col_base])], axis=1)
    return df_output


### stage 3 - preprocessing after feature_generating for splits
def melt_and_clean_for_activity(df, average_activity=True, drop_smiles=True):
    '''
    gcn 要留smile
    '''
    df = df.copy()

    # melt: wide table to long table。gcn 沒有 fp_columns ，這個是for ml
    fp_columns = [col for col in df.columns if 'FP' in col]
    keeped_columns = list(df.columns)[:len(fp_columns)] + ["SMILES"] # fingerprints and SMILES
    df = df.melt(id_vars=keeped_columns, var_name="conc_uM", value_name="activity")
    df = df.sort_values(by=["SMILES", "conc_uM"])

    # delete nan in Activity
    df = df.dropna(subset=['activity'])

    # string to numeric
    df['conc_uM'] = pd.to_numeric(df['conc_uM'], errors='coerce')
    df['activity'] = pd.to_numeric(df['activity'], errors='coerce')

    # log transformation
    df['conc_log'] = np.log10(df['conc_uM'].replace(0, np.nan)) # prevent log(0) crash

    # df = df.drop(['conc_uM'], axis=1)

    # average: activity
    if average_activity:
        group_cols = ['SMILES', 'conc_log']
        agg_col_rules = {
            col: 'first' for col in df.columns
            if col not in group_cols + ['activity']
        }
        agg_col_rules['activity'] = 'mean'
        df = df.groupby(group_cols, as_index=False).agg(agg_col_rules)
    
    # drop SMILES：gcn要留著， ml會移除
    if drop_smiles and 'SMILES' in df.columns: 
        # 如果前面萬一已經 drop 過，就不會因為 SMILES 不存在而報錯
        df = df.drop(['SMILES'], axis=1)


    return df.reset_index(drop=True)

def clean_for_ac50(df, drop_smiles=True):
    '''
    
    移除前面的濃度
    '''

    df = df.copy()
    drop_list =  ['0.0001000000', '0.0003000000', '0.0006116734', '0.00133',
       '0.00297', '0.00673', '0.015', '0.033', '0.075', '0.167', '0.369',
       '0.412', '0.836', '1.842', '2.061', '4.179', '9.216', '20.61', '46.08',
       '92.17', "r2", "fit_ac50_neg_success"]
    df = df.drop(drop_list, axis=1)

    # # average: activity
    # if average_ac50:
    #     group_cols = ['SMILES', 'conc_uM']
    #     agg_col_rules = {
    #         col: 'first' for col in df.columns
    #         if col not in group_cols + ['activity']
    #     }
    #     agg_col_rules['activity'] = 'mean'
    #     df = df.groupby(group_cols, as_index=False).agg(agg_col_rules)
    
    # drop SMILES：gcn要留著， ml會移除
    if drop_smiles and 'SMILES' in df.columns: 
        # 如果前面萬一已經 drop 過，就不會因為 SMILES 不存在而報錯
        df = df.drop(['SMILES'], axis=1)
    
    return df

def preprocess_split_for_activity(split, output_name, output_dir,  average_activity=True, drop_smiles=True):
    '''
    sub-pipeline for stage 3
    ml: drop_smiles=True
    gcn: drop_smiles=False
    
    '''
    split = melt_and_clean_for_activity(split, average_activity, drop_smiles)

    os.makedirs(output_dir, exist_ok=True)

    path = os.path.join(output_dir, f'{output_name}.csv')
    split.to_csv(path, index=False)
    print(f"[INFO] {output_name} Finished !")
    return split


def preprocess_split_for_ac50(split, output_name, output_dir="../data/splits_ac50", drop_smiles=True):
    '''
    sub-pipeline for stage 3
    ml: drop_smiles=True
    gcn: drop_smiles=False
    '''

    split = clean_for_ac50(split, drop_smiles)

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f'{output_name}.csv')
    split.to_csv(path, index=False)
    print(f"[INFO] {output_name} Finished !")
    return split
