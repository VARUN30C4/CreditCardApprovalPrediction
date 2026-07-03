import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from xgboost import XGBClassifier

print("=" * 60)
print("CREDIT CARD APPROVAL PREDICTION")
print("=" * 60)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

application = pd.read_csv("dataset/application_record.csv")
credit = pd.read_csv("dataset/credit_record.csv")

print("\nApplication Dataset Shape :", application.shape)
print("Credit Dataset Shape :", credit.shape)

# --------------------------------------------------
# Create Target Variable
# --------------------------------------------------

credit["TARGET"] = credit["STATUS"].apply(
    lambda x: 1 if x in ["2", "3", "4", "5"] else 0
)

target = credit.groupby("ID")["TARGET"].max().reset_index()

print("\nTarget Created Successfully")

# --------------------------------------------------
# Merge Dataset
# --------------------------------------------------

data = application.merge(target, on="ID", how="inner")

print("\nMerged Dataset Shape :", data.shape)

# --------------------------------------------------
# Handle Missing Values
# --------------------------------------------------

print("\nMissing Values")
print(data.isnull().sum())

data["OCCUPATION_TYPE"] = data["OCCUPATION_TYPE"].fillna("Unknown")

data = data.drop_duplicates()

print("\nAfter Removing Duplicates :", data.shape)

# --------------------------------------------------
# Encode Categorical Columns
# --------------------------------------------------

encoders = {}

categorical_columns = data.select_dtypes(include="object").columns

for column in categorical_columns:

    encoder = LabelEncoder()

    data[column] = encoder.fit_transform(data[column])

    encoders[column] = encoder

print("\nCategorical Encoding Completed")

# --------------------------------------------------
# Features and Target
# --------------------------------------------------

X = data.drop(["ID", "TARGET"], axis=1)

# Save feature order
feature_columns = X.columns.tolist()

y = data["TARGET"]

print("\nFeature Shape :", X.shape)
print("Target Shape :", y.shape)

# --------------------------------------------------
# Train Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Shape :", X_train.shape)
print("Testing Shape :", X_test.shape)

# --------------------------------------------------
# Machine Learning Models
# --------------------------------------------------

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Decision Tree":
        DecisionTreeClassifier(random_state=42),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

    "XGBoost":
        XGBClassifier(
            random_state=42,
            eval_metric="logloss"
        )

}

best_model = None
best_accuracy = 0

print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

for name, model in models.items():

    print(f"\n{name}")

    model.fit(X_train, y_train)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)

    print("Accuracy :", round(accuracy, 4))

    print("Confusion Matrix")

    print(confusion_matrix(y_test, prediction))

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_model = model

# --------------------------------------------------
# Save Files
# --------------------------------------------------

os.makedirs("model", exist_ok=True)

joblib.dump(best_model, "model/model.pkl")

joblib.dump(encoders, "model/encoders.pkl")

joblib.dump(feature_columns, "model/feature_columns.pkl")

print("\n" + "=" * 60)
print("BEST MODEL ACCURACY :", round(best_accuracy, 4))
print("=" * 60)

print("\nModel Saved Successfully")
print("Encoders Saved Successfully")
print("Feature Columns Saved Successfully")

print("\nSaved Files")
print("model/model.pkl")
print("model/encoders.pkl")
print("model/feature_columns.pkl")