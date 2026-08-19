from typing import Tuple
from pathlib import Path
from sklearn.model_selection import train_test_split
import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """
        Load the raw CSV dataset.
    """
    if not Path(file_path).exists():
        print(f"Dataset not found: {file_path}")
    print(f'Loading data... from {file_path}')
    return pd.read_csv(file_path)


def inspect_data(df: pd.DataFrame, target_col: str) -> None:
    """
      Print basic dataset diagnostics.
    """
    print("\n" + "=" * 70)
    print("DATA OVERVIEW")
    print("=" * 70)

    print("\n--- Shape ---")
    print(df.shape)

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Data types ---")
    print(df.dtypes)

    print("\n--- Duplicate rows ---")
    print(df.duplicated().sum())

    print("\n--- Descriptive statistics ---")
    print(df.describe())

    print("\n--- Missing values ---")
    print(df.isna().sum())
    # List of suspicious characters commonly used as placeholders for missing data
    suspicious_values = ['', ' ', '?', '-', '--', 'N/A', 'NA', 'null', 'None']
    print(df.isin(suspicious_values).sum())

    print("\n--- Class Distribution ---")
    counts = df[target_col].value_counts()
    percentages = df[target_col].value_counts(normalize=True) * 100
    for cls in counts.index:
        print(f"Class {cls}: {counts[cls]} ({percentages[cls]:.3f}%)")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.drop_duplicates().copy()
    if 'Time' in df_clean.columns:
        df_clean['Hour'] = (df_clean['Time'] // 3600) % 24
        df_clean = df_clean.drop(columns=['Time'])
    return df_clean


def split_data(df: pd.DataFrame,
               target_col: str,
               train_size: float = 0.64,
               val_size: float = 0.16,
               test_size: float = 0.20,
               random_state: int = 42, ) -> Tuple[
    pd.DataFrame,  # X_train
    pd.DataFrame,  # X_val
    pd.DataFrame,  # X_test
    pd.Series,  # y_train
    pd.Series,  # y_val
    pd.Series,  # y_test
]:
    """
    Split dataset into train, validation, and test sets.

    Default split:
        Train      = 64%
        Validation = 16%
        Test       = 20%

    Stratification is used to preserve the class distribution
    because the fraud class is highly imbalanced.
    """
    total = train_size + val_size + test_size
    if total != 1:
        raise ValueError(
            "train_size + val_size + test_size must equal 1.0"
        )
    x = df.drop(columns=[target_col])
    y = df[target_col]
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y)
    # --------------------------------------------------
    # Step 2: Split remaining 80% into
    # 64% train and 16% validation
    # --------------------------------------------------

    # Validation must represent:
    #
    # 16 / (64 + 16) = 0.20
    #
    # of the remaining 80%.
    val_ratio_within_train_val = (val_size / (train_size + val_size))

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=val_ratio_within_train_val,
        random_state=random_state,
        stratify=y_train_val,
    )

    return x_train, x_val, x_test, y_train, y_val, y_test


def prepare_data(file_path: str | Path,
                 target_col: str,
                 train_size: float = 0.64,
                 val_size: float = 0.16,
                 test_size: float = 0.20,
                 random_state: int = 42, ) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    df = load_data(file_path)
    inspect_data(df, target_col)
    df_clean = clean_data(df)
    return split_data(df_clean, target_col, train_size, val_size, test_size, random_state)
