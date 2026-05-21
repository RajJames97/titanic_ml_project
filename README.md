# Titanic Survival Predictor

My first machine learning engineering project.

This project was built as part of a self-study transition from scientific computing into machine learning engineering and data science.

The goal was not building an advanced model.

The goal was building professional engineering workflow habits:

- Git and version control
- Virtual environments
- Project structure
- Reproducibility
- Documentation
- Feature preprocessing
- Model training pipelines
- Incremental development practices

---

## Project Goal

Train a machine learning model to predict whether a passenger survived the Titanic disaster.

This project intentionally uses a simple baseline model so the focus remains on engineering foundations rather than model complexity.

---

## Dataset

Dataset source:

```python
sns.load_dataset("titanic")
```

Features used:

| Feature | Description |
|----------|-------------|
| pclass | Passenger class |
| sex | Passenger sex |
| age | Passenger age |
| fare | Ticket fare |

Target variable:

```text
survived
```

---

## Engineering Workflow

Project development followed:

```text
Create project structure
↓
Configure Git repository
↓
Create virtual environment
↓
Install dependencies
↓
Load data
↓
Feature preprocessing
↓
Train/test split
↓
Baseline Logistic Regression model
↓
Feature scaling pipeline
↓
Model persistence
↓
Incremental commits
```

---

## Technologies Used

- Python
- pandas
- scikit-learn
- seaborn
- joblib
- Git
- GitHub
- VSCode

---

## Project Structure

```text
titanic_ml/

├── data/
├── notebooks/
├── models/
├── outputs/
├── src/
├── tests/
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Model Pipeline

Current model:

```text
Input Features
↓
Data Cleaning
↓
Feature Encoding
↓
Train/Test Split
↓
StandardScaler
↓
Logistic Regression
↓
Predictions
↓
Saved Model
```

---

## Results

Current model accuracy:

```text
0.793
```

Model artifact saved:

```text
models/titanic_model.pkl
```

---

## Environment Setup

Create environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run project:

```bash
python main.py
```

---

## Future Improvements

Planned improvements:

- Additional feature engineering
- Model comparison experiments
- Cross validation
- Automated evaluation metrics
- Refactor pipeline into src modules
- Unit testing

---

## Key Learning Outcomes

This project emphasised:

- Machine learning engineering workflow
- Reproducibility practices
- Debugging environments
- Git fundamentals
- Pipeline construction
- Incremental software development
