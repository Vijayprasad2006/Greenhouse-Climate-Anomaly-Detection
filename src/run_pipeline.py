import os
import pandas as pd
from data_generator import generate_greenhouse_data
from detectors import run_isolation_forest, run_ewma_control_chart
from evaluator import run_evaluation

def main():
    print("==================================================")
    print("Starting IoT Greenhouse Anomaly Detection Pipeline")
    print("==================================================")
    
    # 1. Create Directories
    os.makedirs('public/data', exist_ok=True)
    
    # 2. Generate Data
    print("\n[Step 1/4] Simulating Greenhouse IoT Time-Series...")
    df = generate_greenhouse_data(days=30, interval_mins=10, seed=42)
    df.to_csv('public/data/greenhouse_iot.csv', index=False)
    print(f"--> Saved raw dataset ({len(df)} rows) to 'public/data/greenhouse_iot.csv'")
    
    # 3. Run Isolation Forest
    print("\n[Step 2/4] Fitting Isolation Forest (Unsupervised ML)...")
    if_scores, if_preds = run_isolation_forest(df, contamination=0.04)
    df['iforest_score'] = if_scores
    df['iforest_pred'] = if_preds
    
    # 4. Run EWMA Control Chart
    print("\n[Step 3/4] Fitting EWMA Control Chart (Residual-based SPC)...")
    ewma_scores, ewma_preds, df_ewma_details = run_ewma_control_chart(df, calibration_days=5, lam=0.15, L=3.2)
    df['ewma_score'] = ewma_scores
    df['ewma_pred'] = ewma_preds
    
    # Merge additional control limit columns for visualization in dashboard
    df['ewma_temp'] = df_ewma_details['ewma_temp']
    df['ewma_humid'] = df_ewma_details['ewma_humid']
    df['ucl_temp'] = df_ewma_details['ucl_temp']
    df['lcl_temp'] = df_ewma_details['lcl_temp']
    df['ucl_humid'] = df_ewma_details['ucl_humid']
    df['lcl_humid'] = df_ewma_details['lcl_humid']
    df['temp_residual'] = df_ewma_details['temp_residual']
    df['humid_residual'] = df_ewma_details['humid_residual']
    
    # Save combined results
    results_path = 'public/data/results.csv'
    df.to_csv(results_path, index=False)
    print(f"--> Saved predictions & control limits to '{results_path}'")
    
    # 5. Run Evaluation
    print("\n[Step 4/4] Evaluating and Comparing Detectors...")
    run_evaluation(df, interval_mins=10)
    
    print("\n==================================================")
    print("Pipeline Execution Completed Successfully!")
    print("==================================================")

if __name__ == '__main__':
    main()
