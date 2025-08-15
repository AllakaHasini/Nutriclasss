import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ==============================
# Paths
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # Folder where app.py is located
DATA_PATH = os.path.join(BASE_DIR, "data", "food_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "target_encoder.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_columns.pkl")

# Ensure model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# ==============================
# Function to train and save model
# ==============================
def train_and_save():
    if not os.path.exists(DATA_PATH):
        st.error(f"CSV file not found at: {DATA_PATH}")
        st.stop()
    
    df = pd.read_csv(DATA_PATH)
    
    # Data cleaning
    df.fillna(df.mean(numeric_only=True), inplace=True)
    df.drop_duplicates(inplace=True)
    
    # Encode non-target object columns
    encoder_dict = {}
    for col in df.columns:
        if df[col].dtype == 'object' and col != 'Category':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoder_dict[col] = le
    
    # Encode target
    target_encoder = LabelEncoder()
    df['Category'] = target_encoder.fit_transform(df['Category'])
    
    # Feature scaling
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    if 'Category' in num_cols:
        num_cols.remove('Category')
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    # Train-test split
    X = df.drop('Category', axis=1)
    y = df['Category']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    st.text("Model trained successfully. Classification report:")
    st.text(classification_report(y_test, y_pred))
    
    # Save model, scaler, encoder, feature columns
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(target_encoder, ENCODER_PATH)
    joblib.dump(encoder_dict, os.path.join(MODEL_DIR, "feature_encoders.pkl"))
    feature_columns = X.columns.tolist()
    joblib.dump(feature_columns, FEATURES_PATH)
    
    return model, scaler, target_encoder, feature_columns

# ==============================
# Load or train model
# ==============================
if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH) 
        and os.path.exists(ENCODER_PATH) and os.path.exists(FEATURES_PATH)):
    st.warning("Model files missing. Training model...")
    model, scaler, encoder, feature_columns = train_and_save()
    st.success("Model, scaler, and encoders are ready!")
else:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)
    feature_columns = joblib.load(FEATURES_PATH)

# ==============================
# App title
# ==============================
st.title("Nutrition Category Predictor")

# ==============================
# User Inputs
# ==============================
inputs = {}
for col in feature_columns:
    inputs[col] = st.number_input(col, min_value=0)

# ==============================
# Predict button
# ==============================
if st.button("Predict Category"):
    # Create DataFrame in the same order as training
    input_df = pd.DataFrame([inputs], columns=feature_columns)

    # Scale numeric columns
    input_df[feature_columns] = scaler.transform(input_df[feature_columns])

    # Predict
    pred = model.predict(input_df)[0]
    category = encoder.inverse_transform([pred])[0]

    st.success(f"Predicted Category: **{category}**")
