# MACHINE LEARNING PROJECT 1: 
# TITANIC SURVIVAL PREDICTOR 
# LOGISTIC REGRESSION
#
# ----------------------------

#%% IMPORTING PACKAGES 

import pandas as pd
import seaborn as sns
import joblib

# IMPORTING TOOLS
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ----------------------------

#%% LOAD DATA

# Using seaborn's built in Titanic dataset

df = sns.load_dataset("titanic")

print("\nFirst few rows:\n")
print(df.head())


# ----------------------------

#%% SELECT FEATURES


# Extracting key data features from Titanic's Dataset: Start with small features for baseline model

features = [
    "pclass",
    "sex",
    "age",
    "fare"
]

X = df[features]
y = df["survived"]


# ----------------------------

#%% DATA CLEANING

# Convert sex column to numerical values using dummy variables

X = pd.get_dummies(
    X,
    columns=["sex"],
    drop_first=True
)

# Fill missing values with median values.

X["age"] = X["age"].fillna(
    X["age"].median()
)

X["fare"] = X["fare"].fillna(
    X["fare"].median()
)


# ----------------------------

#%% TRAIN / TEST SPLIT


# Separating the data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ----------------------------

#%% TRAIN MODEL

# The pipeline first scales the input features, then trains the Logistic Regression model.

# Scaling helps because features like fare, age, and passenger class are measured on different numerical ranges.

model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            solver="liblinear",
            max_iter=1000
        ))
    ]
)

model.fit(
    X_train,
    y_train
)

# ----------------------------

#%% EVALUATE

# Generating predictions with the unseen data set, set aside earlier.

predictions = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"\nModel Accuracy: {accuracy:.3f}")


# ----------------------------

#%% SAVE MODEL
# Save trained model for future runs

joblib.dump(
    model,
    "models/titanic_model.pkl"
)

print("\nModel saved.")