import os
import numpy as np
import pandas as pd

def generate_greenhouse_data(days=30, interval_mins=10, seed=42):
    """
    Generates a realistic 30-day time-series dataset of greenhouse climate measurements:
    - Temperature (°C)
    - Humidity (%)
    - Light (lux)
    - Soil Moisture (%)
    
    Injects several anomalous events:
    - Point anomalies (extreme sensor spikes/drops)
    - Contextual anomalies (normal range values but at the wrong time of day)
    - Collective anomalies (sustained deviations e.g. ventilation failure, heating system stuck)
    """
    np.random.seed(seed)
    
    # Calculate time steps
    steps_per_day = int((24 * 60) / interval_mins)
    total_steps = days * steps_per_day
    
    # Generate timestamp index
    timestamps = pd.date_range(start="2026-06-01 00:00:00", periods=total_steps, freq=f"{interval_mins}min")
    
    # 1. Base Normal Time-series Generation
    # Temperature: diurnal cycle (coolest at 5 AM, warmest at 2 PM) + noise + trend
    time_of_day_hours = timestamps.hour.to_numpy() + timestamps.minute.to_numpy() / 60.0
    
    # Normal temperature cycle: peaks around 14:00 (2 PM)
    temp_diurnal = 22 + 6 * np.sin(2 * np.pi * (time_of_day_hours - 8) / 24.0)
    # Add a slight weekly weather trend
    weather_trend = 2 * np.sin(2 * np.pi * np.arange(total_steps) / (steps_per_day * 7))
    temp_noise = np.random.normal(0, 0.6, total_steps)
    temperature = temp_diurnal + weather_trend + temp_noise
    
    # Humidity: inversely related to temperature + diurnal cycle + noise
    # Peaks around 5 AM when temp is lowest
    humid_diurnal = 65 - 20 * np.sin(2 * np.pi * (time_of_day_hours - 8) / 24.0)
    humid_noise = np.random.normal(0, 1.5, total_steps)
    humidity = humid_diurnal - 0.8 * weather_trend + humid_noise
    humidity = np.clip(humidity, 20, 95)  # Physical boundaries
    
    # Light: Peak during day (10:00 - 16:00), zero at night
    light_diurnal = np.maximum(0, 25000 * np.sin(2 * np.pi * (time_of_day_hours - 6) / 24.0))
    # Add cloudiness factor (random multiplier for daytime light)
    cloud_factor = 1.0 - 0.4 * np.sin(2 * np.pi * np.arange(total_steps) / (steps_per_day * 3.5))**2
    cloud_noise = np.random.uniform(0.7, 1.1, total_steps)
    light = light_diurnal * cloud_factor * cloud_noise
    light[timestamps.hour.to_numpy() < 6] = 0
    light[timestamps.hour.to_numpy() > 20] = 0
    
    # Soil Moisture: Starts high, decays slowly (evapotranspiration), increases abruptly on watering events
    soil_moisture = np.zeros(total_steps)
    current_soil = 75.0
    watering_cycle_days = 3
    for i in range(total_steps):
        # Evapotranspiration speed depends on temp and light
        decay_rate = 0.01 + 0.005 * (temperature[i] - 15) / 15 + 0.005 * (light[i] / 20000)
        current_soil -= max(0.001, decay_rate)
        
        # Check for scheduled watering (e.g. every 3 days at 7:00 AM)
        day_idx = i // steps_per_day
        step_of_day = i % steps_per_day
        if day_idx % watering_cycle_days == 0 and step_of_day == int((7 * 60) / interval_mins):
            current_soil = 80.0 + np.random.uniform(-3, 3)
            
        soil_moisture[i] = current_soil
    soil_moisture = np.clip(soil_moisture, 25, 90)
    
    # Create pandas DataFrame
    df = pd.DataFrame({
        'timestamp': timestamps,
        'temperature': temperature,
        'humidity': humidity,
        'light': light,
        'soil_moisture': soil_moisture,
        'is_anomaly': 0,
        'anomaly_type': 'None',
        'anomaly_id': 0
    })
    
    # 2. Anomaly Injection
    anomaly_events = []
    
    # We will inject:
    # Event 1 (Day 3, 14:00): Point anomaly - extreme temperature spike (sensor glitch)
    # Event 2 (Day 6, 02:00): Contextual anomaly - high temperature at night (heating element stuck on briefly)
    # Event 3 (Day 9, 10:00): Point anomaly - humidity sensor drop (packet loss / zero-reading)
    # Event 4 (Day 12-13): Collective anomaly - ventilation failure (temperature rises steadily and humidity falls, stays high/low for 12 hours)
    # Event 5 (Day 18, 23:00): Contextual anomaly - watering event at night causing anomalous soil moisture spike
    # Event 6 (Day 22-23): Collective anomaly - heating system failure (temperature drops and stays low for 18 hours)
    # Event 7 (Day 26, 12:00): Point anomaly - temporary severe temperature spike (heat lamp glitch)
    
    # Function to inject anomaly and record metadata
    def inject_event(idx_start, duration, col_mods, type_name, event_id):
        idx_end = idx_start + duration
        df.loc[idx_start:idx_end-1, 'is_anomaly'] = 1
        df.loc[idx_start:idx_end-1, 'anomaly_type'] = type_name
        df.loc[idx_start:idx_end-1, 'anomaly_id'] = event_id
        for col, mod_fn in col_mods.items():
            vals = df.loc[idx_start:idx_end-1, col].values
            df.loc[idx_start:idx_end-1, col] = mod_fn(vals)
            
    # Event 1: Temp point spike (+12°C for 2 timesteps)
    idx_1 = 3 * steps_per_day + int(14 * 60 / interval_mins)
    inject_event(idx_1, 2, {'temperature': lambda x: x + 12.0}, 'point_temp_spike', 1)
    
    # Event 2: Temp contextual night spike (+8°C at 2 AM, normal range but wrong time)
    idx_2 = 6 * steps_per_day + int(2 * 60 / interval_mins)
    inject_event(idx_2, 4, {'temperature': lambda x: x + 8.0}, 'contextual_temp_night', 2)
    
    # Event 3: Humid point drop (humidity drops to 5% for 1 timestep)
    idx_3 = 9 * steps_per_day + int(10 * 60 / interval_mins)
    inject_event(idx_3, 1, {'humidity': lambda x: np.ones_like(x) * 5.0}, 'point_humid_drop', 3)
    
    # Event 4: Ventilation Failure (collective anomaly, lasts 12 hours = 72 steps)
    # Temperature rises linearly by 10°C and stays high; humidity drops by 25% and stays low
    idx_4_start = 12 * steps_per_day + int(11 * 60 / interval_mins)
    duration_4 = 72
    def vent_temp_mod(vals):
        n = len(vals)
        ramp = np.minimum(np.arange(n) * 0.35, 10.0)
        return vals + ramp
    def vent_humid_mod(vals):
        n = len(vals)
        ramp = np.minimum(np.arange(n) * 0.8, 25.0)
        return np.maximum(15, vals - ramp)
    inject_event(idx_4_start, duration_4, {'temperature': vent_temp_mod, 'humidity': vent_humid_mod}, 'collective_ventilation_failure', 4)
    
    # Event 5: Soil moisture contextual anomaly (sudden massive watering to saturation at night)
    idx_5 = 18 * steps_per_day + int(23 * 60 / interval_mins)
    inject_event(idx_5, 6, {'soil_moisture': lambda x: np.ones_like(x) * 88.0}, 'contextual_soil_water', 5)
    
    # Event 6: Heating Failure (collective anomaly, lasts 18 hours = 108 steps in freezing/cold spell)
    # Temp drops by 8°C, humidity increases
    idx_6_start = 22 * steps_per_day + int(18 * 60 / interval_mins)
    duration_6 = 108
    def heater_temp_mod(vals):
        n = len(vals)
        ramp = np.minimum(np.arange(n) * 0.25, 8.0)
        return vals - ramp
    def heater_humid_mod(vals):
        n = len(vals)
        ramp = np.minimum(np.arange(n) * 0.4, 15.0)
        return np.minimum(98, vals + ramp)
    inject_event(idx_6_start, duration_6, {'temperature': heater_temp_mod, 'humidity': heater_humid_mod}, 'collective_heating_failure', 6)
    
    # Event 7: Point temp spike (extreme temperature sensor glitch to 50°C)
    idx_7 = 26 * steps_per_day + int(12 * 60 / interval_mins)
    inject_event(idx_7, 1, {'temperature': lambda x: np.ones_like(x) * 49.5}, 'point_temp_spike_extreme', 7)
    
    return df

if __name__ == '__main__':
    # Make sure output directory exists
    os.makedirs('data', exist_ok=True)
    
    print("Generating greenhouse climate data...")
    df = generate_greenhouse_data(days=30, interval_mins=10)
    
    output_path = 'data/greenhouse_iot.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully created and saved to {output_path}")
    print(f"Total entries: {len(df)}")
    print(f"Normal entries: {len(df[df['is_anomaly'] == 0])}")
    print(f"Anomaly entries: {len(df[df['is_anomaly'] == 1])}")
    print("Anomaly events summary:")
    print(df[df['is_anomaly'] == 1].groupby(['anomaly_id', 'anomaly_type']).size())
