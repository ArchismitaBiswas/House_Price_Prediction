import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib

df = pd.read_csv("data/house_prices.csv")

print("\n===== HOUSE PRICE PREDICTION =====\n")

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nMissing Values:\n")

print(df.isnull().sum())

encoder = LabelEncoder()

df["Location"] = encoder.fit_transform(df["Location"])

print("\nDataset Summary\n")

print(df.describe())

plt.figure(figsize=(8,5))

plt.hist(
    df["Price"],
    bins=30
)

plt.title("House Price Distribution")

plt.xlabel("Price")

plt.ylabel("Number of Houses")

plt.savefig("charts/price_distribution.png")

plt.show()

plt.figure(figsize=(8,5))

plt.scatter(
    df["Area"],
    df["Price"]
)

plt.title("Area vs Price")

plt.xlabel("Area")

plt.ylabel("Price")

plt.savefig("charts/area_vs_price.png")

plt.show()

X = df.drop("Price", axis=1)

y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

lr = LinearRegression()

lr.fit(X_train, y_train)

lr_pred = lr.predict(X_test)

dt = DecisionTreeRegressor(
    random_state=42
)

dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

def evaluate(name, y_true, pred):

    mae = mean_absolute_error(
        y_true,
        pred
    )

    mse = mean_squared_error(
        y_true,
        pred
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_true,
        pred
    )

    print(f"\n{name}")

    print("MAE :", round(mae,2))
    print("MSE :", round(mse,2))
    print("RMSE:", round(rmse,2))
    print("R² :", round(r2,3))

    return r2

lr_score = evaluate(
    "Linear Regression",
    y_test,
    lr_pred
)

dt_score = evaluate(
    "Decision Tree",
    y_test,
    dt_pred
)

rf_score = evaluate(
    "Random Forest",
    y_test,
    rf_pred
)

scores = {
    "Linear Regression": lr_score,
    "Decision Tree": dt_score,
    "Random Forest": rf_score
}

best_model = max(
    scores,
    key=scores.get
)

print("\nBest Model:", best_model)

joblib.dump(
    rf,
    "models/best_model.pkl"
)

importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind="barh",
    figsize=(8,5)
)

plt.title("Feature Importance")

plt.savefig(
    "charts/feature_importance.png"
)

plt.show()

plt.figure(figsize=(8,5))

plt.scatter(
    y_test,
    rf_pred
)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.title("Actual vs Predicted")

plt.savefig(
    "charts/actual_vs_predicted.png"
)

plt.show()


plt.figure(figsize=(7,5))

plt.bar(
    scores.keys(),
    scores.values()
)

plt.ylabel("R² Score")

plt.title("Model Comparison")

plt.savefig(
    "charts/model_comparison.png"
)

plt.show()

with open(
    "reports/house_price_report.txt",
    "w",
    encoding="utf-8"
) as report:

    report.write("HOUSE PRICE PREDICTION REPORT\n\n")

    report.write(f"Dataset Size: {len(df)}\n\n")

    report.write("Model Performance\n\n")

    report.write(f"Linear Regression R² : {lr_score:.3f}\n")
    report.write(f"Decision Tree R² : {dt_score:.3f}\n")
    report.write(f"Random Forest R² : {rf_score:.3f}\n\n")

    report.write(f"Best Model : {best_model}\n")


comparison = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "R² Score": [
        lr_score,
        dt_score,
        rf_score
    ]
})

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))    
