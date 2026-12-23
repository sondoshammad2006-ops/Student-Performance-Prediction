import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

df = pd.read_csv('student-mat.csv', sep=';')

print("=== Dataset Overview ===")
print(f"Shape: {df.shape[0]} instances, {df.shape[1]} features")
print(f"\nFeatures:\n{list(df.columns)}")
print(f"\nFirst 5 rows:\n{df.head()}")

# Target: a final grade (G3) of 10 or higher is a pass
df['Pass'] = df['G3'].apply(lambda x: 'Pass' if x >= 10 else 'Fail')

print("\nClass Distribution:")
print(df['Pass'].value_counts())

# Selected features (G1, G2, and G3 are excluded to prevent data leakage)
feature_cols = [
    'age', 'Medu', 'Fedu', 'traveltime', 'studytime',
    'failures', 'famrel', 'freetime', 'goout',
    'Dalc', 'Walc', 'health', 'absences'
]

X = df[feature_cols]
y = LabelEncoder().fit_transform(df['Pass'])   # Fail=0, Pass=1

# Stratified 80/20 train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=30,
    stratify=y
)

print(f"\nTraining Samples : {len(X_train)}")
print(f"Testing Samples  : {len(X_test)}")

# Train the Decision Tree
clf = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=5,
    random_state=30
)

clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred, average=None)
recall = recall_score(y_test, y_pred, average=None)
f1 = f1_score(y_test, y_pred, average=None)

print("\n========== Evaluation ==========")
print(f"Accuracy : {accuracy:.2%}")

print("\nClass\tPrecision\tRecall\t\tF1-score")
print(f"Fail\t{precision[0]:.2f}\t\t{recall[0]:.2f}\t\t{f1[0]:.2f}")
print(f"Pass\t{precision[1]:.2f}\t\t{recall[1]:.2f}\t\t{f1[1]:.2f}")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Fail', 'Pass']
)

fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap='Blues', colorbar=False)

ax.set_title("Confusion Matrix - Student Performance (Decision Tree)",
             fontsize=12,
             fontweight='bold')

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# Feature importance
importance = pd.Series(
    clf.feature_importances_,
    index=feature_cols
).sort_values()

plt.figure(figsize=(8, 6))
importance.plot(kind='barh', color='steelblue')

plt.title("Feature Importance - Decision Tree")
plt.xlabel("Importance")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
