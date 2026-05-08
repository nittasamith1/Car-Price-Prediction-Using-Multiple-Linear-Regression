# Car Price Prediction Using Multiple Linear Regression

## Project Overview
This project implements a Machine Learning model using Multiple Linear Regression (MLR) to predict car prices based on various automobile features such as engine size, horsepower, curb weight, city mileage, and highway mileage.

The project demonstrates the complete workflow of a regression-based machine learning model including:
- Data preprocessing
- Exploratory Data Analysis (EDA)
- Feature selection
- Model training
- Prediction
- Performance evaluation

---

# Dataset Information

## Dataset Name
`scrap price.csv`

The dataset contains information about cars and their specifications.

## Features Used for Prediction
- `enginesize`
- `horsepower`
- `curbweight`
- `citympg`
- `highwaympg`

## Target Variable
- `price`

---

# Technologies and Libraries Used

## Programming Language
- Python

## Libraries
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

# Machine Learning Algorithm

## Multiple Linear Regression

Multiple Linear Regression is a supervised machine learning algorithm used to predict continuous values using multiple independent variables.

### Regression Formula

```math
y = b0 + b1x1 + b2x2 + b3x3 + ... + bnxn
```

Where:
- `y` = Predicted price
- `b0` = Intercept
- `b1, b2` = Regression coefficients
- `x1, x2` = Independent variables

---

# Project Workflow

## 1. Import Libraries

Imported necessary libraries for:
- Data handling
- Visualization
- Machine learning
- Model evaluation

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
```

---

## 2. Load Dataset

Dataset loaded using Pandas.

```python
data = pd.read_csv('scrap price.csv')
```

---

## 3. Data Preprocessing

Performed preprocessing steps such as:
- Checking null values
- Selecting important features
- Converting datatypes
- Removing unnecessary columns

Example:

```python
price = data['price'].astype('int64')
```

---

## 4. Exploratory Data Analysis (EDA)


### Univariate Analysis

Analyzed relationships between:
- Engine size vs Price
- Horsepower vs Price
- Mileage vs Price

---

# Feature Selection

Selected important features for prediction:

```python
X = data[['enginesize', 'horsepower', 'curbweight', 'citympg', 'highwaympg']]
y = data['price']
```

---

# Train-Test Split

Dataset divided into:
- Training Data → 80%
- Testing Data → 20%

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

---

# Model Training

```python
model = LinearRegression()
model.fit(X_train, y_train)
```

---

# Prediction

```python
y_pred = model.predict(X_test)
```

---

# Model Evaluation

The model performance was evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Results

| Metric | Value |
|---|---|
| Mean Absolute Error (MAE) | 2766.59 |
| Mean Squared Error (MSE) | 14528221.27 |
| Root Mean Squared Error (RMSE) | 3811.59 |
| R² Score | 0.816 |

---

# Result Interpretation

- The model achieved an R² score of `0.816`.
- This means the model explains approximately `81.6%` of the variance in car prices.
- The prediction accuracy is considered good for a regression model.

---

# Advantages

- Simple and easy to understand
- Fast model training
- Good prediction accuracy
- Useful for continuous value prediction

---

# Limitations

- Works best for linear relationships
- Sensitive to outliers
- Accuracy depends on feature quality

---

# Applications

- Car price prediction
- House price prediction
- Sales forecasting
- Business analytics
- Market analysis

---

# Future Improvements

- Add more features for better accuracy
- Compare with advanced regression models
- Deploy model using Flask or Streamlit
- Build an interactive web application

---

# Conclusion

This project successfully demonstrates the implementation of Multiple Linear Regression for predicting car prices. The model achieved good accuracy and provides a practical understanding of regression analysis and machine learning workflows.

---

# Folder Structure

```bash
├── MultipleLinearRegression.ipynb
├── scrap price.csv
├── README.md
```

---

# Installation

## Clone Repository

```bash
git clone <[repository-link](https://github.com/nittasamith1/Car-Price-Prediction-Using-Multiple-Linear-Regression)>
```

## Install Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

# Run Project

```bash
jupyter notebook
```

Open:
`MultipleLinearRegression.ipynb`

---
