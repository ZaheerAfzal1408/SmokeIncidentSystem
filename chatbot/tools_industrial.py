import os
import sys
import logging
import pandas as pd
import numpy as np
import joblib
import time
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Dense, LSTM, Input, RepeatVector, TimeDistributed
from sklearn.preprocessing import MinMaxScaler

# Import from your existing asset_mapping
from asset_mapping import (
    get_asset_id, 
    ALL_MAPPINGS, 
    fetch_smoke_data,
)

# 1. SETUP SYS PATH FOR BACKEND IMPORTS
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Now import from backend
from backend.status_evaluator import evaluate_smoke_status

logger = logging.getLogger(__name__)

def prepare_data_for_training(df, asset_name, relative_path):
    """Saves dataframe separately per room to maintain context as requested"""
    base = os.path.join(SMOKE_DATA_DIR, relative_path.replace('smoke_alarms\\', '').replace('smoke_alarms/', ''))
    if not os.path.exists(base):
        os.makedirs(base, exist_ok=True)
        
    df_sorted = df.sort_values(by=['sensor_node', 'sensor_timestamp'], ascending=[True, True])    
        
    csv_path = os.path.join(base, "data.csv")
    df_sorted.to_csv(csv_path, index=False)
    return csv_path

# Constants for Smoke Alarms
SMOKE_TIME_STEPS = 12  # Smoke incidents happen faster than tank levels
SMOKE_MODEL_DIR = "models/smoke_alarms"
SMOKE_DATA_DIR = "data/smoke_alarms"

def engineer_smoke_features(df):
    """
    Prepares smoke alarm features: temp, humi, bat_voltage, bat_percent.
    """
    df = df.copy()
    df['sensor_timestamp'] = pd.to_datetime(df['sensor_timestamp'])
    df = df.sort_values('sensor_timestamp')
    
    # Ensure numeric types for AI features
    features = ['temp', 'humi', 'bat_voltage', 'bat_percent']
    for feat in features:
        df[feat] = pd.to_numeric(df[feat], errors='coerce')
    
    return df.ffill().fillna(0)

def analyze_smoke_incident(asset_name: str):
    """
    Hierarchical Analyst for Smoke Alarm Network.
    Logic: Identify Zone -> Check Cache -> Fetch -> Train (Once) -> Analyze.
    """
    asset_id = get_asset_id(asset_name)
    if not asset_id:
        return f"Error: {asset_name} not recognized."

    # 1. IDENTIFY HIERARCHY (Zone -> Room)
    zone_name = "Unknown"
    for zone, mapping in ALL_MAPPINGS.items():
        if asset_id in mapping:
            zone_name = zone
            break
    
    import re
    def slugify(text):
        return re.sub(r'[^a-zA-Z0-9]', '', text).lower()
        
    slug = slugify(asset_name)
    
    # Pathing: models/smoke_alarms/Zone1/canteen/
    model_dir = os.path.join(SMOKE_MODEL_DIR, zone_name, slug)
    model_path = os.path.join(model_dir, 'model.h5')
    scaler_path = os.path.join(model_dir, 'scalar.pkl')
    config_path = os.path.join(model_dir, 'config.pkl')

    is_cached = os.path.exists(model_path) and os.path.exists(scaler_path)
    fetch_days = 30

    # 2. FETCH DATA
    df_raw = fetch_smoke_data(asset_id, days=fetch_days)
    if df_raw is None or len(df_raw) < SMOKE_TIME_STEPS:
        return f"Error: Insufficient data for {asset_name}."

    # 3. STORE HIERARCHICAL CSV
    # data/smoke_alarms/Zone1/canteen/data.csv
    relative_path = os.path.join(zone_name, slug)
    data_path = prepare_data_for_training(df_raw, asset_name, os.path.join('smoke_alarms', relative_path))

    # 4. TRAIN (One-Time Trigger)
    if not is_cached:
        if not os.path.exists(model_dir): os.makedirs(model_dir)
        logger.info(f"Industrial Hub: Initial Training for {zone_name} Smoke Alarm: {asset_name}")
        
        # Filter for 'ok' or similar safe statuses to build a clean baseline
        train_df = df_raw[df_raw['warn'].isin(['ok', 'mute', 'ok-vol-test'])]
        try:
            # All imports moved to global scope for stability
            
            scaler = MinMaxScaler()
            scaler.fit(train_df[['temp', 'humi', 'bat_voltage', 'bat_percent']].fillna(0))
            joblib.dump(scaler, scaler_path)
            joblib.dump({'threshold': 0.05}, config_path)
            
            # Sequence Autoencoder for Reconstruction incident Target
            inputs = Input(shape=(SMOKE_TIME_STEPS, 4))
            x = LSTM(16, activation='relu')(inputs)
            x = RepeatVector(SMOKE_TIME_STEPS)(x)
            x = LSTM(16, activation='relu', return_sequences=True)(x)
            outputs = TimeDistributed(Dense(4))(x)
            model = tf.keras.Model(inputs, outputs)
            model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError())
            
            # Build proper sequences per-sensor
            X_train = []
            for s_node, group in train_df.groupby('sensor_node'):
                scaled_group = scaler.transform(group[['temp', 'humi', 'bat_voltage', 'bat_percent']].fillna(0))
                for i in range(len(scaled_group) - SMOKE_TIME_STEPS + 1):
                    X_train.append(scaled_group[i : i + SMOKE_TIME_STEPS])
                    
            X_train = np.array(X_train)
            if len(X_train) > 0:
                logger.info(f"Training LSTM on {len(X_train)} chronological sequences. Please wait...")
                model.fit(X_train, X_train, epochs=25, batch_size=8, verbose=0)
                
            model.save(model_path)
            
        except Exception as e:
            logger.error(f"Failed to setup baseline model: {e}")
            return "Error: Smoke training logic failed to mock."

    # 5. PREDICT / ANALYZE
    try:
        model = load_model(model_path, compile=False)
        scaler = joblib.load(scaler_path)
        
        df = engineer_smoke_features(df_raw)
        features = ['temp', 'humi', 'bat_voltage', 'bat_percent']
        
        # Threshold Logic
        threshold = 0.05 
        if os.path.exists(config_path):
            config = joblib.load(config_path)
            threshold = config.get('threshold', 0.05)
            
        sensor_reports = []
        
        # Iteratively process each uniquely identified sensor node
        for s_node, group in df.groupby('sensor_node'):
            if len(group) < SMOKE_TIME_STEPS:
                continue
                
            group = group.sort_values('sensor_timestamp')
            
            scaled_vals = scaler.transform(group[features].values)
            X_seq = np.array([scaled_vals[-SMOKE_TIME_STEPS:]])
            
            X_pred = model.predict(X_seq, verbose=0)
            mse = float(np.mean(np.square(X_seq - X_pred)))
            
            is_ai_incident = mse > threshold
            
            # --- New Status Evaluator Integration ---
            warn_str = str(group['warn'].iloc[-1]).lower()
            latest_temp = float(group.iloc[-1]["temp"])
            latest_humi = float(group.iloc[-1]["humi"])
            latest_bat_v = float(group.iloc[-1]["bat_voltage"])
            
            intensity, status = evaluate_smoke_status(
                incident_detected=is_ai_incident,
                warn_string=warn_str,
                temp=latest_temp,
                humi=latest_humi,
                bat_v=latest_bat_v,
                mse=mse,
                threshold=threshold
            )
            
            logger.info(f"Smoke Result: {asset_name} - {s_node} ({zone_name}) -> {status} [Intensity: {intensity}, MSE: {mse:.4f}]")
            
            sensor_reports.append({
                "name": f"{asset_name} ({s_node})",
                "zone": zone_name,
                "status": status,
                "incident": 1 if status != "Normal" else 0,
                "intensity": intensity,
                "latest_temp": latest_temp,
                "latest_humi": latest_humi,
                "bat_v": latest_bat_v,
                "incident_score": mse,
                "threshold": threshold,
                "timestamp": str(group.iloc[-1]["sensor_timestamp"])
            })

        return sensor_reports if len(sensor_reports) > 0 else f"Error: Insufficient contiguous runtime for {asset_name} sensors."
    except Exception as e:
        logger.error(f"Smoke analysis failure for {asset_name}: {e}")
        return f"Error: {e}"