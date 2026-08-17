import pandas as pd

def load_data():
    print('Loading data...')
    return pd.read_csv('../data/creditcard.csv')