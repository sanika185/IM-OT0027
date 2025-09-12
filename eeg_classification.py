import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE

# Load extracted EEG features
csv_file = r"eeg_bandpower_features.csv"
df = pd.read_csv(csv_file)

# Features and labels
X = df.drop(columns=['Subject', 'Class'])
y = df['Class']

# Show class distribution
print("[INFO] Class distribution:\n", y.value_counts())

# Handle very small classes for SMOTE safely
min_samples = y.value_counts().min()
if min_samples <= 1:
    print(f"[WARN] Some classes have <=1 sample. Dropping these classes for SMOTE.")
    valid_classes = y.value_counts()[y.value_counts() >= 2].index
    mask = y.isin(valid_classes)
    X = X[mask]
    y = y[mask]

# Apply SMOTE if more than one class remains
if len(y.unique()) > 1:
    sm = SMOTE(k_neighbors=1, random_state=42)
    X_res, y_res = sm.fit_resample(X, y)
    print("[INFO] After SMOTE, class distribution:\n", pd.Series(y_res).value_counts())
else:
    X_res, y_res = X, y
    print("[INFO] Only one class remaining, skipping SMOTE.")

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42, stratify=None
)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
clf.fit(X_train, y_train)

# Predict and evaluate
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"[INFO] Test Accuracy: {acc:.4f}")
print("[INFO] Classification Report:\n", classification_report(y_test, y_pred, zero_division=0))

# Save the trained model
model_file = "eeg_classifier_model.pkl"
joblib.dump(clf, model_file)
print(f"[INFO] Trained model saved as {model_file}")

# Save SMOTE object in case you want to resample new data
joblib.dump(sm, "smote_object.pkl")
print("[INFO] SMOTE object saved as smote_object.pkl")
