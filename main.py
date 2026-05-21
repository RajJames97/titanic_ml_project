# TITANIC SURVIVOR PREDICTION TOOL: LOGIISTIC REGRESSION
#
#
#
#---

# IMPORTING PACKAGES

import pandas as pd
import seaborn as sns
import joblib

# IMPORTING TOOLS 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score



# LOAD DATA
df = sns.load_dataset("titanic")

print(df.head())


# SELECT FEATURES
features = ["pclass", "sex", "age", "fare"]

X = df[features]
y = df["survived"]


# BASIC CLEANING
X = pd.get_dummies(X, columns=["sex"], drop_first=True)

X["age"] = X["age"].fillna(X["age"].median())
X["fare"] = X["fare"].fillna(X["fare"].median())


# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# MODEL
model = LogisticRegression()

model.fit(X_train, y_train)


# PREDICTIONS
predictions = model.predict(X_test)


# METRIC
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy:.3f}")


# SAVE MODEL
joblib.dump(model, "models/titanic_model.pkl")

print("Model saved.")