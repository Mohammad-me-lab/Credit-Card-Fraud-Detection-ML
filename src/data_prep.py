from typing import Tuple
from sklearn.model_selection import train_test_split
import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    print('Loading data...')
    return pd.read_csv(file_path)

def inspect_data(df: pd.DataFrame) -> None:
    print("\n--- Data Overview ---")
    print("First 5 rows:")
    print(df.head())
    print(f'{'*' * 60}')

    print(f'Df info:')
    df.info()
    print(f'{'*' * 60}')

    print(f'Shape: \n{df.shape}')
    print('Descriptive statistics:')
    print(df.describe())

    print("\n--- Missing & Duplicate Values ---")
    print(f"Duplicates count: {df.duplicated().sum()}")
    print(f"Missing values count:\n{df.isna().sum()}")
    # List of suspicious characters commonly used as placeholders for missing data
    suspicious_values = ['', ' ', '?', '-', '--', 'N/A', 'NA', 'null', 'None']
    print(df.isin(suspicious_values).sum())

    print("\n--- Class Distribution ---")
    counts = df["Class"].value_counts()
    percentages = df["Class"].value_counts(normalize=True) * 100
    for cls in counts.index:
        print(f"Class {cls}: {counts[cls]} ({percentages[cls]:.3f}%)")

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates().copy()

def split_data(df: pd.DataFrame, target_col: str = 'Class', test_size: float = 0.2, random_state: int = 42) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    x = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(x, y, test_size=test_size, random_state=random_state, stratify=y)

def prepare_data(file_path: str = '../data/creditcard.csv') -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    df = load_data(file_path)
    inspect_data(df)
    df_clean = clean_data(df)
    return split_data(df_clean)

if __name__ == "__main__":
    prepare_data()