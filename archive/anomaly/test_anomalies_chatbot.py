import os
import joblib
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

model_dir = "models/smoke_alarms/Zone 2/QAD/qadlab1f"
data_path = "data/smoke_alarms/Zone 2/QAD/qadlab1f/data.csv"

model_path = os.path.join(model_dir, "model.h5")
scaler_path = os.path.join(model_dir, "scalar.pkl")
config_path = os.path.join(model_dir, "config.pkl")

# Load model & config
if not os.path.exists(model_path):
    print("Model not found. Please trigger chatbot to train first.")
    exit(1)

model = load_model(model_path, compile=False)
scaler = joblib.load(scaler_path)
config = joblib.load(config_path)
threshold = config.get('threshold', 0.05)

df = pd.read_csv(data_path)

SMOKE_TIME_STEPS = 12

incidents = []

for s_node, group in df.groupby('sensor_node'):
    group = group.copy().sort_values('sensor_timestamp')
    features = ['temp', 'humi', 'bat_voltage', 'bat_percent']
    
    # Needs purely numeric conversion 
    for feat in features:
        group[feat] = pd.to_numeric(group[feat], errors='coerce')
    group = group.ffill().fillna(0)
    
    scaled_vals = scaler.transform(group[features].values)
    
    X_train = []
    indices = []
    for i in range(len(scaled_vals) - SMOKE_TIME_STEPS + 1):
        X_train.append(scaled_vals[i : i + SMOKE_TIME_STEPS])
        indices.append(i + SMOKE_TIME_STEPS - 1)
        
    X_train = np.array(X_train)
    if len(X_train) > 0:
        X_pred = model.predict(X_train, verbose=0)
        mses = np.mean(np.square(X_train - X_pred), axis=(1,2))
        
        for idx_inf, mse in enumerate(mses):
            if mse > threshold:
                row_idx = indices[idx_inf]
                timestamp = group.iloc[row_idx]['sensor_timestamp']
                row = group.iloc[row_idx]
                incidents.append({
                    'sensor': s_node,
                    'timestamp': timestamp,
                    'temp': row['temp'],
                    'humi': row['humi'],
                    'bat_voltage': row['bat_voltage'],
                    'warn': row['warn'],
                    'mse': round(float(mse), 4)
                })

df_incidents = pd.DataFrame(incidents)
if len(df_incidents) > 0:
    numeric_incidents = df_incidents[df_incidents['warn'] != 'remove']
    if len(numeric_incidents) > 0:
        print("--- INCIDENTS DETECTED PURELY BY AI METRIC DEVIATION ---")
        print(numeric_incidents.to_string(index=False))
    else:
        print("Only incidents detected were explicit string warnings like 'remove'. No purely numeric deviants > 0.05 MSE.")
else:
    print("No incidents detected.")

