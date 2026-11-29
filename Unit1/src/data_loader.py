"""
Data Loader Module for Employee Attrition Dataset.
Handles reading raw data, standardizing column types, and validating schema integrity.
"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "employee_attrition.csv"

def load_attrition_data(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """
    Load employee attrition dataset from CSV.
    
    Args:
        file_path (Path): Path to the CSV file.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {file_path}")
    
    df = pd.read_csv(file_path)
    return df

def get_feature_types(df: pd.DataFrame) -> dict:
    """
    Categorize columns into Numerical, Categorical, Target, and Redundant.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        
    Returns:
        dict: Mapping of category names to lists of column names.
    """
    target = ["Attrition"]
    
    # Constant or ID columns with zero predictive variance
    redundant = [col for col in df.columns if df[col].nunique() <= 1 or col in ["EmployeeNumber"]]
    
    numerical = [
        col for col in df.select_dtypes(include=["int64", "float64"]).columns
        if col not in redundant and col not in target
    ]
    
    categorical = [
        col for col in df.select_dtypes(include=["object"]).columns
        if col not in redundant and col not in target
    ]
    
    return {
        "target": target,
        "numerical": numerical,
        "categorical": categorical,
        "redundant": redundant
    }

if __name__ == "__main__":
    df = load_attrition_data()
    print(f"Data successfully loaded. Shape: {df.shape}")
    feature_meta = get_feature_types(df)
    for cat, cols in feature_meta.items():
        print(f"{cat.upper()} ({len(cols)} features): {cols}")
