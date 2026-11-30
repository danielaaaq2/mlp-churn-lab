import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.data_loader import load_dataset
from src.model import build_model
from src.evaluate import evaluate


def run_experiment(hidden_layer_sizes=(16, 8), csv_path="data/customer_churn.csv"):
    df = load_dataset(csv_path)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    if "TotalCharges" in df.columns and df["TotalCharges"].dtype == "object":
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")

    df = df.dropna()

    encoder = LabelEncoder()
    for column in df.select_dtypes(include=["object", "string"]).columns:
        df[column] = encoder.fit_transform(df[column])

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    start_time = time.perf_counter()
    model = build_model(hidden_layer_sizes=hidden_layer_sizes)
    model.fit(X_train, y_train)
    elapsed_time = time.perf_counter() - start_time

    accuracy = evaluate(model, X_test, y_test)
    print(
        f"Arquitectura {hidden_layer_sizes} -> "
        f"Accuracy: {accuracy:.4f} | Tiempo: {elapsed_time:.4f}s"
    )
    return accuracy, elapsed_time


if __name__ == "__main__":
    run_experiment((16, 8))