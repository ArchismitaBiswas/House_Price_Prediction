# 🏡 House Price Prediction using Machine Learning

## 📌 Project Overview

This project predicts house prices using Machine Learning regression algorithms based on property features such as area, bedrooms, bathrooms, location, and property age. It demonstrates the complete machine learning workflow, including data preprocessing, feature engineering, model training, evaluation, and visualization.

---

## 🎯 Project Objective

To build a machine learning model that accurately predicts house prices using historical housing data and compare the performance of different regression algorithms.

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

---

## 📂 Project Structure

```
House_Price_Prediction
│
├── data/
│   └── house_prices.csv
│
├── charts/
│   ├── area_vs_price.png
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── price_distribution.png
│
├── models/
│   └── best_model.pkl
│
├── reports/
│   └── house_price_report.txt
│
├── generate_dataset.py
├── main.py
├── README.md
└── requirements.txt
```

---

## 📊 Dataset Features

The dataset contains the following columns:

- Area
- Bedrooms
- Bathrooms
- Location
- Property Age
- Price (Target Variable)

---

## 🤖 Machine Learning Algorithms

The following regression models were trained and compared:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

---

## 📈 Evaluation Metrics

The models were evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## 📉 Visualizations

This project generates several visualizations, including:

- House Price Distribution
- Area vs Price
- Feature Importance
- Actual vs Predicted Prices
- Model Comparison

---

## 🏆 Model Performance

| Model | R² Score |
|--------|---------:|
| Linear Regression | **0.979** |
| Decision Tree Regressor | **0.974** |
| Random Forest Regressor | **0.990** |

**Best Model:** Random Forest Regressor

---

## 🚀 Features

- Generate a realistic housing dataset
- Data preprocessing and encoding
- Train multiple regression models
- Compare model performance
- Predict house prices
- Visualize important trends
- Save the best trained model
- Automatically generate a performance report

---

## ▶️ How to Run

1. Install the required libraries:

```bash
pip install -r requirements.txt
```

2. Generate the dataset:

```bash
python generate_dataset.py
```

3. Run the project:

```bash
python main.py
```

---

## 📄 Output

The project generates:

- House Price Dataset
- Performance Report
- Five Data Visualization Charts
- Saved Machine Learning Model (`best_model.pkl`)

---

## 🎓 Skills Learned

- Data Preprocessing
- Feature Engineering
- Label Encoding
- Regression Modeling
- Model Evaluation
- Data Visualization
- Machine Learning Workflow
- Model Serialization using Joblib

---

## 📌 Conclusion

This project demonstrates a complete supervised machine learning regression pipeline. Multiple regression algorithms were implemented and evaluated, with the Random Forest Regressor achieving the highest prediction accuracy. The project provides practical experience in data preprocessing, model training, performance evaluation, and visualization, making it an excellent beginner-to-intermediate machine learning project.

---
