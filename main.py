from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="Iris Predictor")
BASE_DIR = Path(__file__).resolve().parent
pipeline = joblib.load(BASE_DIR / "iris_pipeline.pkl")
species = ["Iris setosa", "Iris versicolor", "Iris virginica"]

class IrisFeatures(BaseModel):
    sepal_length: float = Field(gt=0, le=20)
    sepal_width: float = Field(gt=0, le=20)
    petal_length: float = Field(gt=0, le=20)
    petal_width: float = Field(gt=0, le=20)

@app.get("/")
def home():
    return FileResponse(BASE_DIR / "templates" / "index.html")

@app.post("/predict")
def predict(data: IrisFeatures):
    features = pd.DataFrame(
        [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]],
        columns=["sepal length (cm)", "sepal width (cm)",
                 "petal length (cm)", "petal width (cm)"]
    )
    prediction = int(pipeline.predict(features)[0])
    probabilities = pipeline.predict_proba(features)[0]
    scores = {species[int(label)]: float(prob * 100)
              for label, prob in zip(pipeline.classes_, probabilities)}
    return {"species": species[prediction],
            "confidence": scores[species[prediction]],
            "probabilities": scores}

# Original route retained.
@app.get("/{num}")
def get_table(num: int):
    return [f"{num} x {i} = {num * i}" for i in range(1, 11)]
