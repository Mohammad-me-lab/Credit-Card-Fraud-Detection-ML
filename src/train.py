from pathlib import Path
import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import experiment
from pandas import DataFrame, Series
from pygments.styles import coffee
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, BayesianRidge
from sklearn.metrics import (
    average_precision_score,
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
from data_prep import prepare_data
import yaml

# ============================================================
# Project paths
# ============================================================
def load_params(params_path: str) -> dict:
    """
    Load experiment configuration from params.yaml.
    """
    with open(params_path, 'r', encoding='utf-8') as f:
        params = yaml.safe_load(f)
    return params

# ============================================================
# Pipeline creation
# ============================================================
def create_preprocessor(x: pd.DataFrame, random_state: int, use_imputer: bool, use_scaler: bool = True) -> Pipeline:
    """
    Build a leakage-safe ColumnTransformer.

    - Scales 'Amount' and 'Hour' (if present in X).
    - If `use_imputer`, applies IterativeImputer (BayesianRidge, max_iter=10)
      before scaling on the same columns.
    - All other columns pass through unchanged.
    """
    scale_cols = [c for c in ["Amount", "Hour"] if c in x.columns]

    steps = []

    if use_imputer:
        imputer = IterativeImputer(
                estimator=BayesianRidge(),
                max_iter=10,
                random_state=random_state
            )
        imputer.set_output(transform='pandas')
        steps.append((
            "imputer", imputer
        ))

    if use_scaler:
        steps.append((
            "scaler",
            ColumnTransformer(
                transformers=[
                    ("scaler", StandardScaler(), scale_cols)
                ],
                remainder="passthrough",
                verbose_feature_names_out=False
            )
        ))

    return Pipeline(steps)

# ============================================================
# Model Pipelines & Param Grids Builder
# ============================================================
def create_model_configs(x: pd.DataFrame, params: dict) -> dict:
    """
    build model pipeline and hyperparameters grids
    """
    models = params["models"]
    random_state = params["data"]["random_state"]
    configs = {}
    preprocessor_with_imputer = create_preprocessor(x, random_state=random_state, use_imputer=True)
    preprocessor = create_preprocessor(x, random_state=random_state, use_imputer=False)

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
            'classifier__C': models['logistic_regression']['C'],
            'classifier__class_weight': models['logistic_regression']['class_weight'],
        },
    }

    # --------------------------------------------------------
    # 2. Decision Tree
    # --------------------------------------------------------
    # dt_pipeline = Pipeline(
    #     steps=[
    #         ('preprocessor', preprocessor_with_imputer),
    #         ('classifier', DecisionTreeClassifier(random_state=random_state)),
    #     ]
    # )
    # configs['decision_tree'] = {
    #     'pipeline': dt_pipeline,
    #     'params': {
    #         'classifier__max_depth': models['decision_tree']['max_depth'],
    #         'classifier__min_sample_leaf': models['decision_tree']['min_sample_leaf'],
    #         'classifier__class_weight': models['decision_tree']['class_weight'],
    #     }
    # }

    # --------------------------------------------------------
    # 3. KNN (K-Nearest Neighbors)
    # --------------------------------------------------------
    # knn_pipeline = Pipeline(
    #     steps=[
    #         ('preprocessor', preprocessor_with_imputer),
    #         ('classifier', KNeighborsClassifier(n_jobs=1)),
    #     ]
    # )
    # configs['knn'] = {
    #     'pipeline': knn_pipeline,
    #     'params': {
    #         'classifier__n_neighbors': models['knn']['n_neighbors'],
    #         'classifier__class_weight': models['knn']['class_weight'],
    #         'classifier__metric': models['knn']['metric'],
    #     }
    # }

    # --------------------------------------------------------
    # 4. XGBoost
    # --------------------------------------------------------
    # xgb_pipeline = Pipeline(
    #     steps=[
    #         ('preprocessor', preprocessor),
    #         ('classifier', XGBClassifier(random_state=random_state, n_jobs=1, eval_metric='logloss')),
    #     ]
    # )
    # configs['xgboost'] = {
    #     'pipeline': xgb_pipeline,
    #     'params': {
    #         'classifier__n_estimators': models['xgboost']['n_estimators'],
    #         'classifier__max_depth': models['xgboost']['max_depth'],
    #         'classifier__learning_rate': models['xgboost']['learning_rate'],
    #         'classifier__scale_pos_weight': models['xgboost']['scale_pos_weight'],
    #     }
    # }

    # --------------------------------------------------------
    # 5. MLP
    # --------------------------------------------------------
    # mlp_pipeline = Pipeline(
    #     steps=[
    #         ('preprocessor', preprocessor),
    #         ('classifier', MLPClassifier(max_iter=500, early_stopping=True, n_iter_no_change=20, random_state=random_state)),
    #     ]
    # )
    # configs['mlp'] = {
    #     'pipeline': mlp_pipeline,
    #     'params': {
    #         'classifier__hidden_layer_sizes': models['mlp']['hidden_layer_sizes'],
    #         'classifier__alpha': models['mlp']['alpha'],
    #         'classifier__learning_rate_init': models['mlp']['learning_rate_init'],
    #     }
    # }
    return configs

# ============================================================
# MLflow
# ============================================================
def setup_mlflow(params: dict, project_path: Path) -> None:
    """
    Configure MLflow tracking.
    """
    db_path = project_path / "mlflow.db"
    artifact_path = project_path / "mlruns"
    # Set Mlflow db path
    # First of all, set the database address
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")

    client = MlflowClient()
    experiment_name = params["mlflow"]["experiment_name"]

    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        client.create_experiment(name=experiment_name, artifact_location=f"file:///{artifact_path}")
    mlflow.set_experiment(experiment_name)

# ============================================================
# Model Pipelines & Param Grids Builder
# ============================================================
def train_and_evaluate_models(params: dict, project_path: Path,
                              x_train: pd.DataFrame, x_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
    """
    Main loop that trains, tunes thresholds, logs everything to MLflow,
    and identifies the best overall model.
    """
    print("\n" + "=" * 70)
    print("Training & Evaluate")
    print("=" * 70)

    # Parent run for entire DVC
    with mlflow.start_run(run_name='dvc_pipeline_execution') as parent_run:
        mlflow.log_params({
            'test_size': params['data']['test_size'],
            'cv_splits': params['cv']['splits'],
            'random_state': params['data']['random_state'],
            'target_column': params['data']['target_column'],
        })
        best_overall_score = -1
        best_overall_model = None
        best_overall_model_name = ""

        for model_name, config in create_model_configs(x_train, params).items():
            print(f"\n================ Training {model_name} ================")

            search = tune_hyperparameters(config, params, x_train, y_train)
            best_cv_score, best_params, cv_results = search.best_score_, search.best_params_, search.cv_results_
            final_estimator = tune_threshold(search.best_estimator_, params, x_train, y_train)

            cv_results = pd.DataFrame(
                search.cv_results_
            )
            cv_results_path = project_path / 'reports' / f'{model_name}_cv_results.csv'
            cv_results.to_csv(cv_results_path, index=False)

            metrics = evaluate_model(final_estimator, x_test, y_test)
            metrics['optimal_threshold'] = final_estimator.best_threshold_

            log_to_mlflow(model_name, final_estimator, best_cv_score, best_params, cv_results_path, metrics)
            test_pr_auc = metrics['test_pr_auc']

            gap = abs(test_pr_auc - best_cv_score)
            model_status = 'HEALTHY'
            robust_score = test_pr_auc
            max_allowed_gap = params['model_selection']['max_allowed_gap']
            penalty_multiplier = params['model_selection']['penalty_multiplier']

            if gap > params['model_selection']['critical_gap_threshold']:
                model_status = 'REJECTED DUE TO OVERFITTING'
                mlflow.set_tag("model_status", model_status)
                robust_score = -1.0
                print(f"⚠️ CRITICAL WARNING: Model {model_name} has a huge generalization gap ({gap:.4f})!")

            # Robust score calc: Subtract a penalty from the test pr auc
            # if there is a gap with the best cv score, to prevent the selection of an overfitted model.
            # By applying a penalty, we lower the model in the ranking
            elif gap > max_allowed_gap:
                model_status = "PENALIZED"
                penalty = (gap - max_allowed_gap) * penalty_multiplier
                robust_score = test_pr_auc - penalty
                mlflow.set_tag("model_status", model_status)
                print(f"⚠️ WARNING: Gap is {gap:.4f}. Applying penalty. Robust Score: {robust_score:.4f}")

            else:
                mlflow.set_tag("model_status", model_status)
                print(f"✅ Healthy model. Gap is acceptable ({gap:.4f}).")

            if robust_score > best_overall_score:
                best_overall_score = robust_score
                best_overall_model = final_estimator
                best_overall_model_name = model_name

        mlflow.set_tag("best_model_name", best_overall_model_name)
        mlflow.set_tag("best_model_test_pr_auc", str(best_overall_score))
        save_artifact(best_overall_model, best_overall_model_name, project_path)

# ============================================================
# Hyperparameter tuning
# ============================================================
def tune_hyperparameters(config, params: dict, x_train: DataFrame, y_train: Series) -> GridSearchCV:
    cv = StratifiedKFold(
        n_splits=params['cv']['splits'],
        random_state=params['data']['random_state'],
        shuffle=True,
    )
    grid_search = GridSearchCV(
        estimator=config['pipeline'],
        param_grid=config['params'],
        cv=cv,
        scoring=params['training']['scoring'],
        n_jobs=1,
        refit=params['training']['refit'],
    )
    grid_search.fit(x_train, y_train)
    return grid_search

# ============================================================
# Threshold tuning
# ============================================================
def tune_threshold(best_estimator, params: dict, x_train: pd.DataFrame, y_train: pd.Series):
    """
        Tune the classification decision threshold.

        Important:
        We do NOT tune threshold on the test set.

        TunedThresholdClassifierCV uses internal CV
    """
    tuned = TunedThresholdClassifierCV(
        estimator=best_estimator,
        scoring=params['threshold']['scoring'],
        cv=params['cv']['threshold'],
        thresholds=params['threshold']['candidates'],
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
    y_pred = best_model.predict(x_test)
    y_pred_proba = best_model.predict_proba(x_test)[:, 1]

    metrics = {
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
def log_to_mlflow(model_name: str, best_model, best_cv_score: float,
                  best_params: dict, cv_results_path: Path, metrics: dict):
    with mlflow.start_run(run_name=model_name, nested=True) as child_run:
        mlflow.log_params(best_params)
        mlflow.log_param('model_type', model_name)
        mlflow.log_param('optimal_threshold', metrics['optimal_threshold'])
        mlflow.log_metric('best_cv_pr_auc', best_cv_score)
        mlflow.log_artifact(str(cv_results_path))
        log_model(best_model, 'best_model')

        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

# ============================================================
# Log Model
# ============================================================
def log_model(model, log_name: str):
    # List of allowed types to fix skops error
    trusted_types = [
        'numpy.dtype',
        'sklearn.impute._iterative._ImputerTriplet',
        'sklearn.metrics._classification.f1_score',
        'sklearn.metrics._scorer._CurveScorer',
        'sklearn.metrics._scorer._Scorer',
        'sklearn.utils._metadata_requests.MetadataRequest',
        'sklearn.utils._metadata_requests.MethodMetadataRequest'
    ]
    mlflow.sklearn.log_model(model, name=log_name, skops_trusted_types=trusted_types)

# ============================================================
# Save artifact
# ============================================================
def save_artifact(model, model_name: str, project_path : Path, file_name : str = 'best_model.pkl'):
    output_dir_path = project_path / 'models'
    output_dir_path.mkdir(parents=True, exist_ok=True)
    file_path = output_dir_path / file_name

    joblib.dump(model, file_path)
    log_model(model, 'final_model')
    print(f"\n💾 Best model ({model_name}) saved to: {file_path}")

if __name__ == "__main__":
    project_path = Path(__file__).resolve().parent.parent
    data_path = project_path / 'data' / 'creditcard.csv'

    if data_path.exists():
        params_path = project_path / "params.yaml"
        params = load_params(str(params_path))
        setup_mlflow(params, project_path)

        x_train, x_test, y_train, y_test = prepare_data(file_path=str(data_path), target_col=params['data']['target_column'])
        train_and_evaluate_models(params, project_path, x_train, x_test, y_train, y_test)
