# Disease Prediction Toolkit repository structure and files

# Folder structure:
# Disease_Prediction_Toolkit/
# ├── data/
# │   ├── heart_disease_uci.csv
# │   └── new_patients.csv
# ├── models/
# │   ├── logistic_regression_model.pkl
# │   ├── decision_tree_model.pkl
# │   └── random_forest_model.pkl
# ├── scripts/
# │   ├── preprocessing.py
# │   ├── train_models.py
# │   ├── evaluate_models.py
# │   └── test_new_patients.py
# ├── visualizations/
# │   ├── confusion_matrix.png
# │   └── roc_curves.png
# └── README.md


# --- scripts/preprocessing.py ---
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer


def preprocess_data(df):
    numeric_features = df.select_dtypes(include=['int64','float64']).columns
    categorical_features = df.select_dtypes(include=['object']).columns

    numeric_transformer = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='mean')), ('scaler', StandardScaler())]), numeric_features)
    ])

    categorical_transformer = ColumnTransformer([
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore'))]), categorical_features)
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

    return preprocessor


# --- scripts/train_models.py ---
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib
from preprocessing import preprocess_data

# Load dataset
 df = pd.read_csv('../data/heart_disease_uci.csv')
df['num'] = (df['num'] > 0).astype(int)
X = df.drop('num', axis=1)
y = df['num']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Preprocess
preprocessor = preprocess_data(X)

# Train models
models = [
    (LogisticRegression(max_iter=1000), 'logistic_regression_model.pkl'),
    (DecisionTreeClassifier(random_state=42), 'decision_tree_model.pkl'),
    (RandomForestClassifier(n_estimators=100, random_state=42), 'random_forest_model.pkl')
]

for model, filename in models:
    pipe = Pipeline([('prep', preprocessor), ('clf', model)])
    pipe.fit(X_train, y_train)
    joblib.dump(pipe, f'../models/{filename}')


# --- scripts/evaluate_models.py ---
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
import joblib

models = ['logistic_regression_model.pkl', 'decision_tree_model.pkl', 'random_forest_model.pkl']
X_test, y_test = ... # load your test split

for model_file in models:
    model = joblib.load(f'../models/{model_file}')
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{model_file} - Confusion Matrix')
    plt.savefig(f'../visualizations/{model_file}_confusion_matrix.png')
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.title(f'{model_file} - ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    plt.savefig(f'../visualizations/{model_file}_roc_curve.png')


# --- scripts/test_new_patients.py ---
import pandas as pd
import joblib

# Load model and new data
model = joblib.load('../models/random_forest_model.pkl')
new_data = pd.read_csv('../data/new_patients.csv')

# Ensure columns match
train_features = model.named_steps['prep'].transformers_[0][2].tolist() + model.named_steps['prep'].transformers_[1][2].tolist()
for col in train_features:
    if col not in new_data.columns:
        new_data[col] = 0
new_data = new_data[[c for c in train_features]]

# Predict
preds = model.predict(new_data)
probs = model.predict_proba(new_data)[:, 1]
new_data['Predicted'] = preds
new_data['Probability'] = probs
new_data['Has_Disease'] = new_data['Predicted'].apply(lambda x: 'Yes' if x==1 else 'No')
new_data.to_csv('../data/predictions_new_patients.csv', index=False)


# --- README.md ---
# Disease Prediction Toolkit

This repository provides scripts to predict heart disease using Logistic Regression, Decision Tree, and Random Forest models.

## Structure
- `data/` : Raw and new patient datasets
- `models/` : Saved trained models
- `scripts/` : Python scripts for preprocessing, training, evaluation, and testing
- `visualizations/` : Confusion matrices and ROC curves

## Usage
1. Preprocess and train models: `python scripts/train_models.py`
2. Evaluate models: `python scripts/evaluate_models.py`
3. Test new patients: `python scripts/test_new_patients.py`

## Dependencies
- pandas, numpy, scikit-learn, matplotlib, seaborn, joblib
