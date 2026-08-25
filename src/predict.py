from pathlib import Path

import bentoml
import joblib
import pandas as pd
from bentoml.io import JSON
from typing import Any

model_ref = bentoml.sklearn.get("best_model:latest")
runner = model_ref.to_runner()

# Crate bento service
svc = bentoml.Service("dvc_model_service", runners=[runner])

# API Endpoint
@svc.api(input=JSON(), output=JSON())
def predict(input_data: dict[str, Any]) -> dict:
    """
    Receives a JSON payload, converts it to DataFrame,
    and returns the model prediction.
    """
    try:
        input_df = pd.DataFrame([input_data])
        input_df["Hour"] = (input_df["Time"] // 3600) % 24
        prediction = runner.predict.run(input_df)
        return {
            "prediction": int(prediction[0]),
            "message": "Fraud" if prediction[0] == 1 else "Normal"
        }
    except Exception as e:
        return {"error": str(e)}