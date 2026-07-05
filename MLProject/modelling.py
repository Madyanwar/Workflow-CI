import argparse
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

def main(data_path):
    mlflow.sklearn.autolog()

    train = pd.read_csv(f"{data_path}/train_preprocessing.csv")
    test = pd.read_csv(f"{data_path}/test_preprocessing.csv")

    X_train, y_train = train.drop(columns=["Churn"]), train["Churn"]
    X_test, y_test = test.drop(columns=["Churn"]), test["Churn"]

    with mlflow.start_run(run_name="ci_random_forest"):
        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        print(f"Akurasi model (CI run): {accuracy:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, default="telco_churn_preprocessing")
    args = parser.parse_args()
    main(args.data_path)