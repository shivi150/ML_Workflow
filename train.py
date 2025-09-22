from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from joblib import dump
# from src.data import load_data, preprocess

def train():
    df = load_data('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
    df = preprocess(df)
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    clf = RandomForestClassifier()
    clf.fit(X_train, y_train)

    dump(clf, 'models/churn_model.joblib')
    print("Model trained and saved.")

if __name__ == "__main__":
    train()
