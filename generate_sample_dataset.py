import pandas as pd
import numpy as np
import random

np.random.seed(42)

n_samples = 1000

data = {
    'Temperature(°C)': np.random.uniform(15, 40, n_samples),
    'Humidity(%)': np.random.uniform(20, 90, n_samples),
    'PM2.5(µg/m³)': np.random.uniform(5, 250, n_samples),
    'PM10(µg/m³)': np.random.uniform(10, 300, n_samples),
    'CO(ppm)': np.random.uniform(0.1, 10, n_samples),
    'NO2(ppb)': np.random.uniform(5, 200, n_samples),
    'SO2(ppb)': np.random.uniform(2, 100, n_samples),
    'O3(ppb)': np.random.uniform(10, 150, n_samples),
}

df = pd.DataFrame(data)

def calculate_aqi_category(row):
    pm25 = row['PM2.5(µg/m³)']

    if pm25 <= 12:
        return 'Good'
    elif pm25 <= 35.4:
        return 'Moderate'
    elif pm25 <= 55.4:
        return 'Unhealthy for Sensitive Groups'
    elif pm25 <= 150.4:
        return 'Unhealthy'
    elif pm25 <= 250.4:
        return 'Very Unhealthy'
    else:
        return 'Hazardous'

df['AQI_Category'] = df.apply(calculate_aqi_category, axis=1)

df.to_csv('sample_air_quality_dataset.csv', index=False)
print(f"Sample dataset created with {n_samples} records!")
print(f"\nCategory distribution:")
print(df['AQI_Category'].value_counts())
