import json
import numpy as np
import pandas as pd

def calculate_metrics(y_true, y_pred):
    """
    Computes standard classification metrics.
    """
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * (precision * tpr) / (precision + tpr) if (precision + tpr) > 0 else 0.0
    
    return {
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'tn': int(tn),
        'tpr': float(tpr),
        'fpr': float(fpr),
        'precision': float(precision),
        'f1_score': float(f1)
    }

def evaluate_detection_latency(df, pred_col, interval_mins=10):
    """
    Calculates the detection latency for each injected anomaly event.
    Anomaly events are grouped by their unique 'anomaly_id' (excluding normal data where anomaly_id == 0).
    
    Returns:
    - A dictionary of event-specific latency details.
    - Average latency (in minutes) for successfully detected events.
    """
    event_ids = df[df['anomaly_id'] > 0]['anomaly_id'].unique()
    event_latencies = {}
    detected_count = 0
    total_latency_sum = 0.0
    
    for event_id in sorted(event_ids):
        # Extract slices of dataframe corresponding to this event
        event_df = df[df['anomaly_id'] == event_id]
        event_indices = event_df.index
        start_idx = event_indices[0]
        event_type = event_df['anomaly_type'].iloc[0]
        start_time = event_df['timestamp'].iloc[0]
        
        # Check if the detector flagged any point during this event
        detections = event_df[event_df[pred_col] == 1]
        
        if len(detections) > 0:
            # First index within the event where anomaly was detected
            first_detection_idx = detections.index[0]
            # Latency in number of steps
            latency_steps = int(first_detection_idx - start_idx)
            latency_mins = int(latency_steps * interval_mins)
            
            detected = True
            detected_count += 1
            total_latency_sum += float(latency_mins)
        else:
            latency_steps = None
            latency_mins = None  # Undetected
            detected = False
            
        event_latencies[str(event_id)] = {
            'event_id': int(event_id),
            'type': event_type,
            'start_time': start_time.strftime('%Y-%m-%d %H:%M:%S'),
            'duration_mins': int(len(event_df) * interval_mins),
            'detected': detected,
            'latency_mins': latency_mins
        }
        
    avg_latency = float(total_latency_sum / detected_count) if detected_count > 0 else None
    
    return event_latencies, avg_latency

def run_evaluation(df, interval_mins=10):
    """
    Runs full evaluation comparing Isolation Forest and EWMA Control Chart.
    Saves metrics summaries to json.
    """
    y_true = df['is_anomaly'].values
    
    # 1. Compute classification metrics
    iforest_metrics = calculate_metrics(y_true, df['iforest_pred'].values)
    ewma_metrics = calculate_metrics(y_true, df['ewma_pred'].values)
    
    # 2. Compute detection latencies
    iforest_event_details, iforest_avg_lat = evaluate_detection_latency(df, 'iforest_pred', interval_mins)
    ewma_event_details, ewma_avg_lat = evaluate_detection_latency(df, 'ewma_pred', interval_mins)
    
    # Add average latencies to metrics
    iforest_metrics['avg_latency_mins'] = iforest_avg_lat
    ewma_metrics['avg_latency_mins'] = ewma_avg_lat
    
    # Compile full metrics report
    report = {
        'isolation_forest': {
            'metrics': iforest_metrics,
            'events': iforest_event_details
        },
        'ewma_control_chart': {
            'metrics': ewma_metrics,
            'events': ewma_event_details
        }
    }
    
    # Save report
    with open('public/data/metrics.json', 'w') as f:
        json.dump(report, f, indent=4)
        
    print("Metrics evaluation complete!")
    print("\n--- Isolation Forest ---")
    print(f"F1-Score: {iforest_metrics['f1_score']:.4f} | FPR: {iforest_metrics['fpr']:.4f} | Avg Latency: {iforest_avg_lat} mins")
    print("\n--- EWMA Control Chart ---")
    print(f"F1-Score: {ewma_metrics['f1_score']:.4f} | FPR: {ewma_metrics['fpr']:.4f} | Avg Latency: {ewma_avg_lat} mins")
    
    return report
