import pandas as pd
from joblib import load

def predict(input_data: pd.DataFrame):
    model = load('models/churn_model.joblib')
    return model.predict(input_data)
