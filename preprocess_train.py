import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import os

# ==============================
# Paths
# ==============================
DATA_PATH = os.path.join("nutrition project", "data", "food_data.csv")
MODEL_DIR = os.path.join("nutrition project", "model")

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

# Check if CSV exists
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"CSV file not found at: {DATA_PATH}")

# ==============================
# Load Dataset
# ==============================
df = pd.read_csv(DATA_PATH)
print("Initial Data:\n", df.head())

# ==============================
# Data Cleaning
# ==============================
df.fillna(df.mean(numeric_only=True), inplace=True)  # Fill numeric NaN
df.drop_duplicates(inplace=True)  # Remove duplicates

# ==============================
# Encode Non-Numeric Columns (except target)
# ==============================
encoder_dict = {}
for col in df.columns:
    if df[col].dtype == 'object' and col != 'Category':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoder_dict[col] = le

# ==============================
# Encode Target Column
# ==============================
target_encoder = LabelEncoder()
df['Category'] = target_encoder.fit_transform(df['Category'])

# ==============================
# Feature Scaling
# ==============================
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
if 'Category' in num_cols:
    num_cols.remove('Category')

scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# ==============================
# Train-Test Split
# ==============================
X = df.drop('Category', axis=1)
y = df['Category']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# Model Training
# ==============================
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ==============================
# Model Evaluation
# ==============================
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ==============================
# Save Model, Scaler, Encoders, and Feature Columns
# ==============================
joblib.dump(model, os.path.join(MODEL_DIR, "model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(target_encoder, os.path.join(MODEL_DIR, "target_encoder.pkl"))
joblib.dump(encoder_dict, os.path.join(MODEL_DIR, "feature_encoders.pkl"))

# Save feature columns to ensure Streamlit inputs match training
feature_columns = X.columns.tolist()
joblib.dump(feature_columns, os.path.join(MODEL_DIR, "feature_columns.pkl"))

print("\nModel, scaler, encoders, and feature columns saved successfully!")
