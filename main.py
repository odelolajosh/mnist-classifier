from contextlib import asynccontextmanager
from typing import Any
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ann import preprocess_input, predict
from mnist_utils import load_model
import numpy as np

app = FastAPI()

config = {}

def getParameters():
    if not "parameters" in config:
        model_path = "model/mnist_hidden20_epoch10000_20250907-025719.npz"
        parameters, _ = load_model(model_path)
        config["parameters"] = parameters
    return config["parameters"]


@app.get("/ping")
def ping():
    return "Pong"


class PredictRequest(BaseModel):
    pixels: list


@app.post("/predict")
def predict_handwriting(body: PredictRequest) -> Any:
    pixels = body.pixels  # must be length 784
    X = preprocess_input([pixels])

    parameters = getParameters()

    predictions, probabilities = predict(parameters, X)

    print("predictions", predictions)

    return {
        "predictions": int(np.squeeze(predictions)),
        "probabilities": probabilities.tolist()
    }

app.mount("/", StaticFiles(directory="public", html=True), name="public")