"""
Quick Start Script for Air Quality Dashboard
Automatically generates sample data and trains initial model
"""

import os
import sys
import subprocess

print("=" * 70)
print("  AIR QUALITY DASHBOARD - QUICK START")
print("=" * 70)

print("\n📦 Checking dependencies...")
try:
    import pandas
    import sklearn
    import matplotlib
    import seaborn
    import joblib
    import pyttsx3
    from PIL import Image
    print("✅ All dependencies found!")
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("\n💡 Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("✅ Dependencies installed!")

print("\n📊 Generating sample dataset...")
exec(open('generate_sample_dataset.py').read())

print("\n🧠 Training initial model...")
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

df = pd.read_csv(r"C:\Users\rajsh\OneDrive\Desktop\AirQualityMonitoring\dataset\air_quality_dataset.csv")

features = ['Temperature(°C)', 'Humidity(%)', 'PM2.5(µg/m³)', 'PM10(µg/m³)',
            'CO(ppm)', 'NO2(ppb)', 'SO2(ppb)', 'O3(ppb)']
target = 'AQI_Category'

X = df[features]
y = df[target]

y_encoded = y.astype('category').cat.codes
category_mapping = dict(enumerate(y.astype('category').cat.categories))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

joblib.dump(model, 'initial_model.pkl')
joblib.dump(scaler, 'initial_scaler.pkl')

print(f"✅ Model trained successfully!")
print(f"   Accuracy: {accuracy:.2%}")
print(f"   Saved as: initial_model.pkl")

print("\n" + "=" * 70)
print("  SETUP COMPLETE!")
print("=" * 70)
print("\n🚀 To start the dashboard, run:")
print("   python enhanced_air_quality_dashboard.py")
print("\n📝 Then:")
print("   1. Load Model: Select 'initial_model.pkl'")
print("   2. Load Scaler: Select 'initial_scaler.pkl'")
print("   3. Start using the dashboard!")
print("\n" + "=" * 70)
