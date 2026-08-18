from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import OneClassSVM
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit,
    TunedThresholdClassifierCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from data_prep import prepare_data
import yaml

PROJECT_PATH = Path(__file__).resolve().parent.parent
PARAMS_PATH = PROJECT_PATH / "params.yaml"

# ============================================================
# Project paths
# ============================================================

def load_params() -> dict:
    """
        Load experiment configuration from params.yaml.
    """
    with open(PARAMS_PATH, 'r', encoding='utf-8') as f:
        params = yaml.safe_load(f)
    return params

# ============================================================
# Pipeline creation
# ============================================================

def create_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    """
    Create leakage-safe preprocessing & transformations
    :param x:
    :return ColumnTransformer:
    """
    numeric_features = x.columns.tolist()
    numeric_pipeline = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])
    transformer = ColumnTransformer(transformers=[
        ('num', numeric_pipeline, numeric_features),
    ], remainder='drop')
    return transformer
