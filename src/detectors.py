import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def preprocess_features(df):
    """
    Performs feature engineering to prepare the dataset for the Isolation Forest.
    To capture contextual anomalies (e.g., high temperature at midnight), we engineer:
    - Time-of-day sinusoidal features (hour_sin, hour_cos)
    - Lag differences (1-hour delta for temperature and humidity to capture sudden rates of change)
    """
    df_feat = df.copy()
    
    # Time-of-day features (diurnal cycle representation)
    time_of_day_hours = df_feat['timestamp'].dt.hour + df_feat['timestamp'].dt.minute / 60.0
    df_feat['hour_sin'] = np.sin(2 * np.pi * time_of_day_hours / 24.0)
    df_feat['hour_cos'] = np.cos(2 * np.pi * time_of_day_hours / 24.0)
    
    # Lag differences (1-hour difference = 6 intervals of 10 mins)
    df_feat['temp_diff_1h'] = df_feat['temperature'].diff(periods=6).fillna(0)
    df_feat['humid_diff_1h'] = df_feat['humidity'].diff(periods=6).fillna(0)
    
    return df_feat

def run_isolation_forest(df, contamination=0.05, random_state=42):
    """
    Fits an Isolation Forest model on the engineered features.
    Returns:
    - anomaly_scores: Float series of anomaly scores (scaled so that more positive = normal, negative = anomaly).
      In sklearn: anomaly score = decision_function(X). Negative values mean anomalies.
    - predictions: Binary series (1 for anomaly, 0 for normal).
    """
    # Preprocess features
    df_feat = preprocess_features(df)
    
    # Feature columns to train on
    features = [
        'temperature', 'humidity', 'light', 'soil_moisture',
        'hour_sin', 'hour_cos', 'temp_diff_1h', 'humid_diff_1h'
    ]
    
    X = df_feat[features].values
    
    # Initialize and fit Isolation Forest
    # We train unsupervised on the entire dataset
    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X)
    
    # In sklearn: decision_function returns raw anomaly scores.
    # Scores are negative for anomalies, positive for normal.
    raw_scores = model.decision_function(X)
    
    # Convert prediction to standard binary indicator: 1 = anomaly, 0 = normal
    # sklearn returns -1 for anomaly and 1 for normal
    preds = model.predict(X)
    binary_preds = np.where(preds == -1, 1, 0)
    
    # Normalize score for easier visual interpretation (0 to 1, where 1 is highly anomalous)
    # Raw scores range from approx -0.5 (most anomalous) to +0.2 (most normal)
    min_score = raw_scores.min()
    max_score = raw_scores.max()
    normalized_scores = 1.0 - (raw_scores - min_score) / (max_score - min_score + 1e-8)
    
    return normalized_scores, binary_preds

def run_ewma_control_chart(df, calibration_days=5, lam=0.15, L=3.0):
    """
    Implements an EWMA (Exponentially Weighted Moving Average) Control Chart.
    Since climate data has strong diurnal cycles, running EWMA on raw values
    leads to high false positives.
    
    Instead, this algorithm:
    1. Fits a baseline diurnal cycle (mean and std dev) for each 10-minute interval of the day
       using the calibration period (which we assume is mostly normal).
    2. Subtracts this diurnal cycle to get "residuals".
    3. Runs EWMA on the temperature and humidity residuals.
    4. Computes dynamic control limits (UCL & LCL).
    5. Flags points exceeding control limits.
    """
    df_ewma = df.copy()
    steps_per_day = int(144)  # 24 hours * 6 steps/hour
    calibration_steps = calibration_days * steps_per_day
    
    # Extract minute of the day as the interval key (0 to 1430)
    df_ewma['time_key'] = df_ewma['timestamp'].dt.hour * 60 + df_ewma['timestamp'].dt.minute
    
    # 1. Calibration Phase: Calculate normal diurnal statistics (mean & std) for each time_key
    calibration_data = df_ewma.iloc[:calibration_steps]
    
    diurnal_stats = calibration_data.groupby('time_key').agg({
        'temperature': ['mean', 'std'],
        'humidity': ['mean', 'std']
    })
    
    # Flatten columns
    diurnal_stats.columns = ['temp_mean', 'temp_std', 'humid_mean', 'humid_std']
    
    # Join statistics back to the main dataframe
    df_ewma = df_ewma.join(diurnal_stats, on='time_key')
    
    # Fill any NaNs with dataset-wide stats (just in case)
    df_ewma['temp_mean'] = df_ewma['temp_mean'].fillna(df_ewma['temperature'].mean())
    df_ewma['temp_std'] = df_ewma['temp_std'].fillna(df_ewma['temperature'].std())
    df_ewma['humid_mean'] = df_ewma['humid_mean'].fillna(df_ewma['humidity'].mean())
    df_ewma['humid_std'] = df_ewma['humid_std'].fillna(df_ewma['humidity'].std())
    
    # 2. Residual Calculation
    df_ewma['temp_residual'] = df_ewma['temperature'] - df_ewma['temp_mean']
    df_ewma['humid_residual'] = df_ewma['humidity'] - df_ewma['humid_mean']
    
    # Standard deviation of residuals during calibration period
    cal_temp_res_std = df_ewma.iloc[:calibration_steps]['temp_residual'].std()
    cal_humid_res_std = df_ewma.iloc[:calibration_steps]['humid_residual'].std()
    
    # 3. EWMA Calculation
    # We will compute EWMA on the residuals
    temp_res = df_ewma['temp_residual'].values
    humid_res = df_ewma['humid_residual'].values
    n = len(df_ewma)
    
    ewma_temp = np.zeros(n)
    ewma_humid = np.zeros(n)
    
    # Initial EWMA value is the mean of residuals (which is ~0)
    ewma_temp[0] = temp_res[0]
    ewma_humid[0] = humid_res[0]
    
    for t in range(1, n):
        ewma_temp[t] = lam * temp_res[t] + (1 - lam) * ewma_temp[t-1]
        ewma_humid[t] = lam * humid_res[t] + (1 - lam) * ewma_humid[t-1]
        
    df_ewma['ewma_temp'] = ewma_temp
    df_ewma['ewma_humid'] = ewma_humid
    
    # 4. Control Limits Calculation
    # The variance of the EWMA statistic is:
    # Var(EWMA_t) = s^2 * (lam / (2-lam)) * (1 - (1-lam)^(2t))
    # We calculate the standard deviation for each timestep t
    t_indices = np.arange(1, n + 1)
    factor = np.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam)**(2.0 * t_indices)))
    
    df_ewma['ucl_temp'] = L * cal_temp_res_std * factor
    df_ewma['lcl_temp'] = -L * cal_temp_res_std * factor
    
    df_ewma['ucl_humid'] = L * cal_humid_res_std * factor
    df_ewma['lcl_humid'] = -L * cal_humid_res_std * factor
    
    # 5. Anomaly Flagging
    # Flag if EWMA of temperature or humidity exceeds the control limits
    temp_anom = (df_ewma['ewma_temp'] > df_ewma['ucl_temp']) | (df_ewma['ewma_temp'] < df_ewma['lcl_temp'])
    humid_anom = (df_ewma['ewma_humid'] > df_ewma['ucl_humid']) | (df_ewma['ewma_humid'] < df_ewma['lcl_humid'])
    
    df_ewma['ewma_temp_anomaly'] = temp_anom.astype(int)
    df_ewma['ewma_humid_anomaly'] = humid_anom.astype(int)
    df_ewma['ewma_anomaly_pred'] = (temp_anom | humid_anom).astype(int)
    
    # Calculate a custom anomaly score for EWMA based on maximum relative violation
    # Max Z-value ratio: max(|EWMA| / UCL)
    temp_ratio = np.abs(df_ewma['ewma_temp']) / (df_ewma['ucl_temp'] + 1e-8)
    humid_ratio = np.abs(df_ewma['ewma_humid']) / (df_ewma['ucl_humid'] + 1e-8)
    # Combine normalized EWMA violation scores into a single anomaly score between 0 and 1
    combined_ratio = np.maximum(temp_ratio, humid_ratio)
    # Clip and normalize so that 1.0 represents threshold (L-standard deviations) and higher is greater anomaly
    normalized_ewma_score = np.clip(combined_ratio / 1.5, 0.0, 1.0)
    
    return normalized_ewma_score, df_ewma['ewma_anomaly_pred'].values, df_ewma
