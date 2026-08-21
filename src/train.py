from pathlib import Path
from typing import Tuple

import mlflow
import pandas as pd
from pandas import DataFrame, Series
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import OneClassSVM
import xgboost as xgb
from sklearn.linear_model import LogisticRegression, BayesianRidge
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
    StratifiedKFold,
    TunedThresholdClassifierCV,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from data_prep import prepare_data, split_data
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
def create_preprocessor(x: pd.DataFrame, use_imputer: bool, random_state: int) -> Pipeline:
    """
    Create leakage-safe preprocessing & transformations
    """
    scale_cols = [col for col in ['Amount', 'Hour'] if col in x.columns]
    scaler_transformer = ColumnTransformer(
        transformers=[
            'scale', StandardScaler(), scale_cols
        ],
        remainder='passthrough'
    )
    if not use_imputer:
        return Pipeline(steps=[
            'scaler', scaler_transformer
        ])
    imputer = IterativeImputer(estimator=BayesianRidge, max_iter=10, random_state=random_state)
    imputer.set_output(transform='pandas')

    return Pipeline(steps=[
        ('imputer', imputer),
        ('scaler', scaler_transformer),
    ])


# ============================================================
# Model Pipelines & Param Grids Builder
# ============================================================
def create_model_configs(x: pd.DataFrame, params: dict) -> dict:
    """
    build model pipeline and hyperparameters grids
    """

    preprocessor_with_imputer = create_preprocessor(x, use_imputer=True, random_state=params["random_seed"])
    preprocessor = create_preprocessor(x, use_imputer=False, random_state=params["random_seed"])
    model_params = params["model_params"]
    random_state = params["project"]["random_seed"]
    configs = {}

    # --------------------------------------------------------
    # 1. Logistic Regression
    # --------------------------------------------------------
    logistic_pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor_with_imputer),
            ('classifier', LogisticRegression(max_iter=1000, random_state=random_state)),
        ])
    configs['logistic_regression'] = {
        'pipeline': logistic_pipeline,
        'params': {
            'classifier__c': model_params['logistic_regression']['C'],
            'classifier__class_weight': model_params['logistic_regression']['class_weight'],
        },
    }

    # --------------------------------------------------------
    # 2. Decision Tree
    # --------------------------------------------------------
    dt_pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor_with_imputer),
            ('classifier', DecisionTreeClassifier(random_state=random_state)),
        ]
    )
    configs['decision_tree'] = {
        'pipeline': dt_pipeline,
        'params': {
            'classifier__max_depth': model_params['decision_tree']['max_depth'],
            'classifier__min_sample_leaf': model_params['decision_tree']['min_sample_leaf'],
            'classifier__class_weight': model_params['decision_tree']['class_weight'],
        }
    }

    # --------------------------------------------------------
    # 3. KNN (K-Nearest Neighbors)
    # --------------------------------------------------------
    knn_pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor_with_imputer),
            ('classifier', KNeighborsClassifier(n_jobs=1)),
        ]
    )
    configs['knn'] = {
        'pipeline': knn_pipeline,
        'params': {
            'classifier__n_neighbors': model_params['knn']['n_neighbors'],
            'classifier__class_weight': model_params['knn']['class_weight'],
            'classifier__metric': model_params['knn']['metric'],
        }
    }

    # --------------------------------------------------------
    # 4. XGBoost
    # --------------------------------------------------------
    xgb_pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', XGBClassifier(random_state=random_state, n_jobs=1, eval_metric='logloss')),
        ]
    )
    configs['xgboost'] = {
        'pipeline': xgb_pipeline,
        'params': {
            'classifier__n_estimators': model_params['xgboost']['n_estimators'],
            'classifier__max_depth': model_params['xgboost']['max_depth'],
            'classifier__learning_rate': model_params['xgboost']['learning_rate'],
            'classifier__scale_pos_weight': model_params['xgboost']['scale_pos_weight'],
        }
    }
    return configs


# ============================================================
# MLflow
# ============================================================
def setup_mlflow(params: dict) -> None:
    """
    Configure MLflow tracking.
    """
    mlflow.set_tracking_uri(params["project"]["tracking_uri"])
    mlflow.set_experiment(params["project"]["experiment_name"])

# ============================================================
# Model Pipelines & Param Grids Builder
# ============================================================
def train_and_evaluate_models(params: dict):
    """
    Main loop that trains, tunes thresholds, logs everything to MLflow,
    and identifies the best overall model.
    """
    x_train, x_test, y_train, y_test = split_data(target_col=params['data']['target_col'])
    setup_mlflow(params)

    # Parent run for entire DVC
    with mlflow.start_run(run_name='dvc_pipeline_execution') as parent_run:
        mlflow.log_params({
            'test_size': params['data']['test_size'],
            'cv_splits': params['data']['n_splits'],
            'random_state': params['project']['random_state'],
            'target_column': params['data']['target_column'],
        })
        best_overall_score = -1
        best_overall_model = None
        best_overall_model_name = ""
        best_overall_threshold = 0.5

        for model_name, config in create_model_configs(x_train, params).items():
            print(f"\n================ Training {model_name} ================")

            best_estimator, best_cv_score, best_params = tune_hyperparameters(config, params, x_train, y_train)
            final_estimator = tune_threshold(
                best_estimator,
                params['threshold']['scoring'],
                params['threshold']['candidate'], 3, x_train, y_train)

            metrics = evaluate_model(final_estimator, x_test, y_test)
            log_to_mlflow(model_name, final_estimator, best_cv_score, best_params, metrics)

            if metrics['test_pr_auc'] > best_overall_score:
                best_overall_score = best_cv_score
                best_overall_model = final_estimator
                best_overall_model_name = model_name
                best_overall_threshold = final_estimator.best_threshold_

        mlflow.set_tag("best_model_name", best_overall_model_name)
        mlflow.set_tag("best_model_test_pr_auc", str(best_overall_score))

# ============================================================
# Hyperparameter tuning
# ============================================================
def tune_hyperparameters(config, params: dict, x_train: DataFrame, y_train: Series) -> Tuple:
    cv = StratifiedKFold(
        n_splits=params['data']['n_splits'],
        shuffle=True,
        random_state=params['project']['random_state'],
    )
    grid_search = GridSearchCV(
        estimator=params['pipeline'],
        param_grid=config['params'],
        cv=cv,
        scoring=params['training']['scoring'],
        n_jobs=1,
        refit=True,
    )
    grid_search.fit(x_train, y_train)
    return grid_search.best_estimator_, grid_search.best_score_, grid_search.best_params_

# ============================================================
# Threshold tuning
# ============================================================
def tune_threshold(best_estimator, threshold_scoring: str, thresholds: int, cv: int, x_train, y_train):
    """
        Tune the classification decision threshold.

        Important:
        We do NOT tune threshold on the test set.

        TunedThresholdClassifierCV uses internal CV
    """
    tuned = TunedThresholdClassifierCV(
        estimator=best_estimator,
        scoring=threshold_scoring,
        cv=cv,
        thresholds=thresholds,
        refit=True,
        n_jobs=1
    )
    tuned.fit(x_train, y_train)
    return tuned

# ============================================================
# Evaluate model
# ============================================================
def evaluate_model(best_model, x_test: pd.DataFrame, y_test:pd.Series) -> dict:
    """
    Evaluate final model on Test(Unseen) data
    """
    y_pred = best_model.predict(x_test, y_test)
    y_pred_proba = best_model.predict_proba(y_pred)[:, 1]

    metrics = {
        'optimal_threshold': best_model.best_threshold_,
        'test_pr_auc': average_precision_score(y_test, y_pred_proba),
        'test_roc_auc': roc_auc_score(y_test, y_pred_proba),
        'test_f1': f1_score(y_test, y_pred),
        'test_precision': precision_score(y_test, y_pred),
        'test_recall': recall_score(y_test, y_pred)
    }
    return metrics

# ============================================================
# Log to MLFlow
# ============================================================
def log_to_mlflow(model_name: str, best_model, best_cv_score: float, best_params: dict, metrics: dict):
    with mlflow.start_run(run_name=model_name, nested=True) as child_run:
        mlflow.log_params(best_params)
        mlflow.log_param('model_type', model_name)
        mlflow.log_param('optimal_threshold', metrics['optimal_threshold'])
        mlflow.log_metric('best_cv_pr_auc', best_cv_score)

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)
        mlflow.sklearn.log_model(best_model, artifact_path='best_model')

