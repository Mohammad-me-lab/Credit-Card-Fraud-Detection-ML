import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    print('Loading data...')
    return pd.read_csv(file_path)

def inspect_data(df: pd.DataFrame) -> None:
    print("\n--- Data Overview ---")
    print(f'Df sample:\n{df.head()}', end='\n\n')
    print(f'{'*' * 60}')
    print(f'Df info:\n{df.info}', end='\n\n')
    print(f'{'*' * 60}')
    print(f'Shape: \n\t{df.shape}, '
          f'\nDescriptive statistics:\n{df.describe()}')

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