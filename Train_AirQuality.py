# ==========================================================
#  Train_AirQuality.py
#  Real-Time Air Quality Monitoring - Model Training Script
#  Developed by RAJ SHARMA
# ==========================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# === File Paths ===
DATA_PATH = r"C:\Users\rajsh\OneDrive\Desktop\AirQualityMonitoring\dataset\air_quality_dataset.csv"
MODEL_PATH = r"C:\Users\rajsh\OneDrive\Desktop\AirQualityMonitoring\models\air_quality_model.pkl"
SCALER_PATH = r"C:\Users\rajsh\OneDrive\Desktop\AirQualityMonitoring\models\scaler.pkl"

# === Load Dataset ===
print("📥 Loading dataset...")
df = pd.read_csv(DATA_PATH)

# === Features and Target ===
features = ['Temperature(°C)', 'Humidity(%)', 'PM2.5(µg/m³)', 'PM10(µg/m³)', 
            'CO(ppm)', 'NO2(ppb)', 'SO2(ppb)', 'O3(ppb)']
target = 'AQI_Category'

X = df[features]
y = df[target]

# === Encode Target Labels ===
y_encoded = y.astype('category').cat.codes  # Converts categories to numbers
category_mapping = dict(enumerate(y.astype('category').cat.categories))
print("Category Mapping:", category_mapping)

# === Scale Features ===
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# === Split Dataset ===
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

# === Train Model ===
print("🧠 Training RandomForest model...")
model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

# === Save Model and Scaler ===
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("✅ Model and scaler saved successfully!")
print(f"Model: {MODEL_PATH}")
print(f"Scaler: {SCALER_PATH}")
