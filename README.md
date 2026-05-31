# IoT Greenhouse Climate Anomaly Detection

![BioDome Anomaly Detection Dashboard](public/greenhouse_banner.png)

This project implements a complete time-series anomaly detection pipeline to detect abnormal climate patterns (temperature, humidity, soil moisture, and light spikes/drops) in smart greenhouse IoT networks. 

It implements, compares, and visualizes two different methodologies:
1. **Isolation Forest** (Advanced Machine Learning - Unsupervised)
2. **EWMA Control Chart** (Statistical Process Control Baseline - Residual-based)

---

## 🛠️ Project Structure
```
ML-proj-Vijay/
├── data/                    # Generated datasets and comparison results
│   ├── greenhouse_iot.csv   # Raw simulated climate data
│   ├── results.csv          # Combined data, predictions, and intermediate states
│   └── metrics.json         # Performance metrics & event analysis (JSON report)
├── src/                     # Core Python processing modules
│   ├── __init__.py
│   ├── data_generator.py    # Time-series simulator with 7 distinct anomaly injections
│   ├── detectors.py         # Isolation Forest & EWMA Control Chart algorithms
│   ├── evaluator.py         # Evaluator for TPR, FPR, and event detection latency
│   └── run_pipeline.py      # Orchestrator to run generation, training, and evaluation
├── public/                  # Dashboard frontend code
│   ├── index.html           # Interactive HTML dashboard layout
│   ├── styles.css           # Futuristic glassmorphism styling
│   ├── app.js               # Frontend simulation engine & Chart.js graph hooks
│   └── greenhouse_banner.png# Holographic IoT greenhouse visualization banner
├── run_dashboard.py         # Lightweight Python web server (CORS-friendly HTTP server)
└── README.md                # Documentation (this file)
```

---

## 🔬 Core Algorithms & Methodologies

### 1. Isolation Forest (Machine Learning)
Isolation Forest detects anomalies by randomly partitioning features. Since anomalies are rare and have distinct feature values, they require fewer splits to be isolated.
* **Feature Engineering**: To capture *contextual* anomalies (e.g., high temperatures at midnight) and *rate of change* anomalies, we engineer:
  * **Sinusoidal time features**: `hour_sin` & `hour_cos` representing time-of-day.
  * **1-Hour Lag Deltas**: `temp_diff_1h` & `humid_diff_1h` representing rate of change.
  * **Multi-sensor correlation**: Fit on all variables (`temperature`, `humidity`, `light`, `soil_moisture`) together.
* **Properties**: Robust to high-dimensional datasets and complex non-linear correlations.

### 2. Residual-Based EWMA Control Chart (Statistical Baseline)
Exponentially Weighted Moving Average (EWMA) is a statistical process control chart highly sensitive to small shifts.
* **Diurnal Climate Accommodation**: In greenhouses, temperature and humidity naturally cycle during the day, which would cause a simple static control chart to trigger endless false alarms. Instead, this algorithm:
  1. Computes a normal **diurnal profile** (mean and standard deviation for each 10-minute slot of the day) using a calibration period (Days 1–5).
  2. Calculates **residuals** ($X_t - \mu_{diurnal}$).
  3. Computes the EWMA statistic on the residuals:
     $$EWMA_t = \lambda \cdot e_t + (1 - \lambda) \cdot EWMA_{t-1}$$
  4. Flags points violating dynamic Upper/Lower Control Limits ($UCL, LCL$):
     $$UCL_t = L \cdot \sigma_e \sqrt{\frac{\lambda}{2-\lambda}[1 - (1-\lambda)^{2t}]}$$

---

## 📈 Performance Comparison Results

A summary of the baseline run with $\lambda = 0.15, L = 3.2\sigma$, and $4\%$ Isolation Forest contamination:

| Metric | Isolation Forest (ML) | EWMA Control Chart (SPC) |
| :--- | :---: | :---: |
| **F1-Score** | **0.3706** | 0.1598 |
| **False Positive Rate (FPR)** | **2.54%** | 45.25% |
| **True Positive Rate (TPR)** | 48.6% | **83.3%** |
| **Average Detection Latency** | 23.3 mins | **5.7 mins** |

### The False Positive vs. Latency Trade-Off
* **Isolation Forest** is highly precise. It achieves an extremely low false alarm rate (**2.54%**) but is slightly slower to detect anomalies (**23.3 minutes** average latency), as it requires multiple anomalous intervals to isolate the trend.
* **EWMA Control Chart** is highly sensitive. It reacts almost instantly (**5.7 minutes** average latency) but is prone to continuous alarms (**45.25%** FPR) during natural environmental variations or slow returns to baseline conditions.

---

## 🚀 How to Run the Project

### 1. Prerequisite Libraries
Ensure you have `pandas`, `numpy`, and `scikit-learn` installed:
```bash
pip install pandas numpy scikit-learn
```

### 2. Execute the Anomaly Detection Pipeline
Run the pipeline script to simulate the dataset, fit the models, and output predictions:
```bash
python src/run_pipeline.py
```
This generates the data files inside `data/` and prints a summary report in the console.

### 3. Launch the Dashboard
Start the local HTTP server to launch the premium dashboard:
```bash
python run_dashboard.py
```
Open your browser and navigate to **[http://localhost:8000](http://localhost:8000)**.

---

## 📊 Dashboard Features
* **KPI Metric Cards**: Compare F1, FPR, TPR, and Average Latency side-by-side.
* **Dynamic Parameter Sliders**: Tweak Isolation Forest Contamination, EWMA L-value, or EWMA $\lambda$ dynamically. The client-side JS engine will instantly recalculate all statistics and update the charts in real-time.
* **Interactive Time-series Plot**: Zoom into weekly views or toggle visibility of detectors and ground truth anomalies.
* **Anomaly Log Table**: Inspect the 7 injected anomaly events, showing trigger time, duration, detector success, and comparative speed.
