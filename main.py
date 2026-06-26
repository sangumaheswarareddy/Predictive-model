# ==============================================
# PREDICTIVE MODELING USING MACHINE LEARNING
# TITANIC DATASET
# ==============================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# ==============================================
# LOAD DATASET
# ==============================================

print("=" * 70)
print("        PREDICTIVE MODELING USING MACHINE LEARNING")
print("                 TITANIC DATASET")
print("=" * 70)

df = pd.read_csv("dataset/Titanic.csv")

print("\n✅ Dataset Loaded Successfully!\n")

print("First 5 Rows:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:\n")
print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())

# ==============================================
# DATA PREPROCESSING
# ==============================================

print("\n" + "=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

# Fill missing Age values with median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column (too many missing values)
df.drop("Cabin", axis=1, inplace=True)

# Drop unnecessary columns
df.drop(["PassengerId", "Name", "Ticket"], axis=1, inplace=True)

# Encode categorical columns
encoder = LabelEncoder()

df["Sex"] = encoder.fit_transform(df["Sex"])
df["Embarked"] = encoder.fit_transform(df["Embarked"])

print("\n✅ Data Preprocessing Completed Successfully!")

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nProcessed Dataset:")
print(df.head())

# ==============================================
# FEATURE SELECTION & TRAIN-TEST SPLIT
# ==============================================

print("\n" + "=" * 70)
print("FEATURE SELECTION & TRAIN-TEST SPLIT")
print("=" * 70)

# Features (Independent Variables)
X = df.drop("Survived", axis=1)

# Target (Dependent Variable)
y = df["Survived"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print(y.name)

# Split the dataset into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n✅ Dataset Split Successfully!")

print(f"\nTraining Samples : {X_train.shape[0]}")
print(f"Testing Samples  : {X_test.shape[0]}")

print(f"\nTraining Features Shape : {X_train.shape}")
print(f"Testing Features Shape  : {X_test.shape}")

# ==============================================
# TRAIN MACHINE LEARNING MODELS
# ==============================================

print("\n" + "=" * 70)
print("TRAINING MACHINE LEARNING MODELS")
print("=" * 70)

# Decision Tree Model
decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)

print("✅ Decision Tree Model Trained Successfully!")

# Random Forest Model
random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train, y_train)

print("✅ Random Forest Model Trained Successfully!")

# ==============================================
# MODEL PREDICTION & EVALUATION
# ==============================================

import os

# Create images folder if it doesn't exist
os.makedirs("images", exist_ok=True)

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

# Predictions
dt_pred = decision_tree.predict(X_test)
rf_pred = random_forest.predict(X_test)

# Accuracy
dt_accuracy = accuracy_score(y_test, dt_pred)
rf_accuracy = accuracy_score(y_test, rf_pred)

print(f"\nDecision Tree Accuracy : {dt_accuracy:.4f}")
print(f"Random Forest Accuracy: {rf_accuracy:.4f}")

# Classification Report
print("\nRandom Forest Classification Report\n")
print(classification_report(y_test, rf_pred))

# ==============================================
# CONFUSION MATRIX
# ==============================================

cm = confusion_matrix(y_test, rf_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

# Save image
plt.savefig("images/confusion_matrix.png", dpi=300)

plt.show()
plt.close()

print("✅ confusion_matrix.png saved in images folder.")

# ==============================================
# ROC CURVE
# ==============================================

y_prob = random_forest.predict_proba(X_test)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,6))

plt.plot(fpr, tpr, linewidth=2,
         label=f"AUC = {roc_auc:.3f}")

plt.plot([0,1],[0,1],'r--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()

# Save image
plt.savefig("images/roc_curve.png", dpi=300)

plt.show()
plt.close()

print("✅ roc_curve.png saved in images folder.")

# ==============================================
# FEATURE IMPORTANCE
# ==============================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": random_forest.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance\n")
print(importance)

plt.figure(figsize=(8,5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")

plt.tight_layout()

# Save image
plt.savefig("images/feature_importance.png", dpi=300)

plt.show()
plt.close()

print("✅ feature_importance.png saved in images folder.")

# ==============================================
# MODEL ACCURACY COMPARISON
# ==============================================

models = ["Decision Tree", "Random Forest"]
accuracies = [dt_accuracy, rf_accuracy]

plt.figure(figsize=(7,5))

bars = plt.bar(models, accuracies)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height(),
        f"{bar.get_height():.2%}",
        ha="center",
        va="bottom",
        fontsize=11
    )

plt.ylim(0,1)

plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")

plt.tight_layout()

# Save image
plt.savefig("images/model_accuracy.png", dpi=300)

plt.show()
plt.close()

print("✅ model_accuracy.png saved in images folder.")

# ==============================================
# FINAL MODEL SUMMARY
# ==============================================

print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)

best_model = "Decision Tree"
best_accuracy = dt_accuracy

if rf_accuracy > dt_accuracy:
    best_model = "Random Forest"
    best_accuracy = rf_accuracy

print(f"""
Dataset              : Titanic Dataset
Total Records        : {len(df)}
Training Records     : {len(X_train)}
Testing Records      : {len(X_test)}

Decision Tree Accuracy : {dt_accuracy:.2%}
Random Forest Accuracy : {rf_accuracy:.2%}

Best Performing Model : {best_model}
Best Accuracy          : {best_accuracy:.2%}

Generated Files
---------------
✔ confusion_matrix.png
✔ roc_curve.png
✔ feature_importance.png
✔ model_accuracy.png

Project Completed Successfully!
""")

print("=" * 70)

# ==============================================
# SAVE TRAINED MODEL
# ==============================================

import os
import joblib

os.makedirs("models", exist_ok=True)

joblib.dump(random_forest, "models/random_forest_model.pkl")

print("\n✅ Random Forest model saved successfully!")
print("Location: models/random_forest_model.pkl")

# ==============================================
# SAVE CLEANED DATASET
# ==============================================

os.makedirs("output", exist_ok=True)

df.to_csv("output/processed_titanic.csv", index=False)

print("✅ Processed dataset saved!")

# ==============================================
# SAVE MODEL RESULTS
# ==============================================

results = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy": [dt_accuracy, rf_accuracy]
})

results.to_csv("output/model_results.csv", index=False)

print("✅ Model results saved!")

# ==============================================
# TOP FEATURES
# ==============================================

print("\nTop Important Features")

print("-" * 40)

print(importance.head(10))

import time

start = time.time()

end = time.time()

print(f"\nExecution Time : {end-start:.2f} Seconds")