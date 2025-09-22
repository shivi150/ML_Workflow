from src.train import train
from os.path import exists

def test_model_saved():
    train()
    assert exists("models/churn_model.joblib")
