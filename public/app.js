// Application State
let rawData = [];
let parsedData = {
    timestamps: [],
    temperature: [],
    humidity: [],
    light: [],
    soil_moisture: [],
    is_anomaly: [],
    anomaly_type: [],
    anomaly_id: [],
    // Isolation Forest precomputed scores
    iforest_score: [],
    // EWMA precomputed variables
    temp_residual: [],
    humid_residual: []
};

// Current Model Parameters (Editable by Sliders)
let config = {
    if_contamination: 0.04,   // 4%
    ewma_l: 3.2,              // 3.2 std devs
    ewma_lambda: 0.15          // smoothing factor
};

// Standard deviation of residuals calculated from calibration period (first 5 days = 720 points)
let calibrationStats = {
    temp_res_std: 0.6,
    humid_res_std: 1.5
};

// Selection States
let currentMetric = 'temperature'; // temperature, humidity, auxiliary
let currentTimeRange = 'all';      // all, week1, week2, week3, week4, anomalies
let activeTab = 'overview';
let activeEwmaSubChart = 'temperature';

// Chart instances
let mainChart = null;
let ewmaChart = null;
let distChart = null;

// Dynamic model predictions
let iforestPredictions = [];
let ewmaPredictions = [];
let ewmaTempValues = [];
let ewmaHumidValues = [];
let ewmaUclTemp = [];
let ewmaLclTemp = [];
let ewmaUclHumid = [];
let ewmaLclHumid = [];

// Event data structures from JSON
let originalMetrics = null;

// Initialize Dashboard
document.addEventListener("DOMContentLoaded", () => {
    loadData();
});

// Switch Sidebar Tabs
function switchTab(tabId) {
    activeTab = tabId;
    
    // Toggle active buttons
    document.querySelectorAll('.nav-btn').forEach(btn => btn.classList.remove('active'));
    document.getElementById(`tab-${tabId}`).classList.add('active');
    
    // Toggle content sections
    document.querySelectorAll('.tab-content').forEach(section => section.classList.remove('active'));
    document.getElementById(`content-${tabId}`).classList.add('active');
    
    // Re-render charts when visible to prevent canvas size bugs
    if (tabId === 'overview') {
        if (mainChart) mainChart.update();
    } else if (tabId === 'models') {
        setTimeout(() => {
            initEwmaChart();
            initDistChart();
        }, 100);
    }
}

// Load results from CSV and metrics from JSON
async function loadData() {
    try {
        // Fetch metrics JSON first (contains event descriptions)
        const metricsRes = await fetch('/data/metrics.json');
        originalMetrics = await metricsRes.json();
        
        // Fetch results CSV
        const csvRes = await fetch('/data/results.csv');
        const csvText = await csvRes.text();
        
        parseCSV(csvText);
        calculateCalibrationStats();
        runSimulation(); // Runs the models with initial configurations
        updateDashboard();
        initMainChart();
        
    } catch (err) {
        console.error("Error loading dashboard data:", err);
        // Fallback: If running locally without server, try to fetch from relative paths
        try {
            const metricsRes = await fetch('../data/metrics.json');
            originalMetrics = await metricsRes.json();
            const csvRes = await fetch('../data/results.csv');
            const csvText = await csvRes.text();
            parseCSV(csvText);
            calculateCalibrationStats();
            runSimulation();
            updateDashboard();
            initMainChart();
        } catch (e) {
            alert("Failed to load dataset files. Please ensure you have run 'python src/run_pipeline.py' and are running the local dashboard server.");
        }
    }
}

// Basic CSV Parser
function parseCSV(text) {
    const lines = text.trim().split('\n');
    const headers = lines[0].split(',');
    
    // Clear state
    rawData = [];
    for (const key in parsedData) {
        parsedData[key] = [];
    }
    
    for (let i = 1; i < lines.length; i++) {
        if (!lines[i]) continue;
        const values = lines[i].split(',');
        const row = {};
        headers.forEach((h, idx) => {
            row[h] = values[idx];
        });
        rawData.push(row);
        
        // Parse into arrays
        parsedData.timestamps.push(new Date(row.timestamp));
        parsedData.temperature.push(parseFloat(row.temperature));
        parsedData.humidity.push(parseFloat(row.humidity));
        parsedData.light.push(parseFloat(row.light));
        parsedData.soil_moisture.push(parseFloat(row.soil_moisture));
        parsedData.is_anomaly.push(parseInt(row.is_anomaly));
        parsedData.anomaly_type.push(row.anomaly_type);
        parsedData.anomaly_id.push(parseInt(row.anomaly_id));
        
        parsedData.iforest_score.push(parseFloat(row.iforest_score));
        parsedData.temp_residual.push(parseFloat(row.temp_residual));
        parsedData.humid_residual.push(parseFloat(row.humid_residual));
    }
}

// Calculate standard deviation of residuals in calibration period (first 5 days = 720 steps)
function calculateCalibrationStats() {
    const calSteps = 5 * 144; // 5 days * 144 steps/day
    const tempRes = parsedData.temp_residual.slice(0, calSteps);
    const humidRes = parsedData.humid_residual.slice(0, calSteps);
    
    const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
    const std = (arr, m) => Math.sqrt(arr.map(x => Math.pow(x - m, 2)).reduce((a, b) => a + b, 0) / arr.length);
    
    calibrationStats.temp_res_std = std(tempRes, mean(tempRes));
    calibrationStats.humid_res_std = std(humidRes, mean(humidRes));
}

// JavaScript Anomaly Simulation Engine
// Performs real-time parameter tweaking instantly in the browser
function runSimulation() {
    const n = parsedData.timestamps.length;
    
    // --- 1. Isolation Forest Dynamic Thresholding ---
    // In our Python generator, lower score = more normal, higher score = more anomalous (0 to 1).
    // The contamination represents the percentage of values that should be flagged.
    // We sort the scores to find the score threshold at the (100 - contamination) percentile.
    const sortedScores = [...parsedData.iforest_score].sort((a, b) => a - b);
    const thresholdIdx = Math.floor(n * (1.0 - config.if_contamination));
    const iforestScoreThreshold = sortedScores[thresholdIdx];
    
    iforestPredictions = parsedData.iforest_score.map(score => score >= iforestScoreThreshold ? 1 : 0);
    
    // --- 2. EWMA Control Chart Dynamic Calculation ---
    ewmaTempValues = new Float64Array(n);
    ewmaHumidValues = new Float64Array(n);
    ewmaUclTemp = new Float64Array(n);
    ewmaLclTemp = new Float64Array(n);
    ewmaUclHumid = new Float64Array(n);
    ewmaLclHumid = new Float64Array(n);
    ewmaPredictions = new Uint8Array(n);
    
    const tempRes = parsedData.temp_residual;
    const humidRes = parsedData.humid_residual;
    const lam = config.ewma_lambda;
    const L = config.ewma_l;
    
    // Initialize first value
    ewmaTempValues[0] = tempRes[0];
    ewmaHumidValues[0] = humidRes[0];
    
    // Pre-calculate factors for control limits
    // factor_t = sqrt( (lambda / (2-lambda)) * (1 - (1-lambda)^(2t)) )
    const lambdaFactor = lam / (2.0 - lam);
    
    for (let t = 0; t < n; t++) {
        if (t > 0) {
            // EWMA recurrence formula: Z_t = lambda * X_t + (1 - lambda) * Z_{t-1}
            ewmaTempValues[t] = lam * tempRes[t] + (1 - lam) * ewmaTempValues[t-1];
            ewmaHumidValues[t] = lam * humidRes[t] + (1 - lam) * ewmaHumidValues[t-1];
        }
        
        // Control limits
        const timeFactor = Math.sqrt(lambdaFactor * (1.0 - Math.pow(1.0 - lam, 2.0 * (t + 1))));
        
        ewmaUclTemp[t] = L * calibrationStats.temp_res_std * timeFactor;
        ewmaLclTemp[t] = -L * calibrationStats.temp_res_std * timeFactor;
        
        ewmaUclHumid[t] = L * calibrationStats.humid_res_std * timeFactor;
        ewmaLclHumid[t] = -L * calibrationStats.humid_res_std * timeFactor;
        
        // Flag anomaly if it exceeds UCL or LCL
        const tempAnom = (ewmaTempValues[t] > ewmaUclTemp[t]) || (ewmaTempValues[t] < ewmaLclTemp[t]);
        const humidAnom = (ewmaHumidValues[t] > ewmaUclHumid[t]) || (ewmaHumidValues[t] < ewmaLclHumid[t]);
        
        ewmaPredictions[t] = (tempAnom || humidAnom) ? 1 : 0;
    }
}

// Calculate and render all dashboard metrics
function updateDashboard() {
    const yTrue = parsedData.is_anomaly;
    
    const ifMetrics = evaluateDetector(yTrue, iforestPredictions, 'iforest');
    const ewmaMetrics = evaluateDetector(yTrue, ewmaPredictions, 'ewma');
    
    // Update KPI UI Elements
    displayMetrics('if', ifMetrics);
    displayMetrics('ewma', ewmaMetrics);
    
    // Populate Tab 3 Logs Table
    populateAnomalyLogs(ifMetrics.eventDetails, ewmaMetrics.eventDetails);
}

// Evaluation engine for metrics and latency
function evaluateDetector(yTrue, yPred, modelType) {
    let tp = 0, fp = 0, fn = 0, tn = 0;
    const n = yTrue.length;
    
    for (let i = 0; i < n; i++) {
        if (yTrue[i] === 1 && yPred[i] === 1) tp++;
        else if (yTrue[i] === 0 && yPred[i] === 1) fp++;
        else if (yTrue[i] === 1 && yPred[i] === 0) fn++;
        else tn++;
    }
    
    const tpr = (tp + fn) > 0 ? (tp / (tp + fn)) : 0;
    const fpr = (fp + tn) > 0 ? (fp / (fp + tn)) : 0;
    const precision = (tp + fp) > 0 ? (tp / (tp + fp)) : 0;
    const f1 = (precision + tpr) > 0 ? (2 * precision * tpr / (precision + tpr)) : 0;
    
    // Compute Event-level latency
    const eventDetails = {};
    const intervalMins = 10;
    
    // Find unique anomalies in original JSON
    const eventsConfig = originalMetrics ? originalMetrics.isolation_forest.events : {};
    
    for (const key in eventsConfig) {
        const ev = eventsConfig[key];
        const eventId = ev.event_id;
        
        // Find indices of this event
        const eventIndices = [];
        for (let i = 0; i < n; i++) {
            if (parsedData.anomaly_id[i] === eventId) {
                eventIndices.push(i);
            }
        }
        
        const startIdx = eventIndices[0];
        let detected = false;
        let latencyMins = null;
        
        for (let idx of eventIndices) {
            if (yPred[idx] === 1) {
                detected = true;
                latencyMins = (idx - startIdx) * intervalMins;
                break;
            }
        }
        
        eventDetails[eventId] = {
            event_id: eventId,
            type: ev.type,
            start_time: ev.start_time,
            duration_mins: ev.duration_mins,
            detected: detected,
            latency_mins: latencyMins
        };
    }
    
    // Compute average latency
    let latSum = 0;
    let latCount = 0;
    for (const key in eventDetails) {
        if (eventDetails[key].detected) {
            latSum += eventDetails[key].latency_mins;
            latCount++;
        }
    }
    const avgLatency = latCount > 0 ? (latSum / latCount) : null;
    
    return {
        tp, fp, fn, tn,
        tpr, fpr, precision, f1_score: f1,
        avg_latency_mins: avgLatency,
        eventDetails
    };
}

// Display metrics on UI card
function displayMetrics(prefix, m) {
    document.getElementById(`${prefix}-f1`).textContent = m.f1_score.toFixed(3);
    document.getElementById(`${prefix}-fpr`).textContent = (m.fpr * 100).toFixed(2) + '%';
    document.getElementById(`${prefix}-tpr`).textContent = (m.tpr * 100).toFixed(1) + '%';
    document.getElementById(`${prefix}-latency`).textContent = m.avg_latency_mins !== null ? m.avg_latency_mins.toFixed(0) + ' min' : 'N/A';
    
    document.getElementById(`${prefix}-tp`).textContent = m.tp;
    document.getElementById(`${prefix}-fp`).textContent = m.fp;
    document.getElementById(`${prefix}-fn`).textContent = m.fn;
    document.getElementById(`${prefix}-tn`).textContent = m.tn;
}

// Populate Anomaly Logs Tab
function populateAnomalyLogs(ifEvents, ewmaEvents) {
    const tbody = document.getElementById("anomaly-log-tbody");
    tbody.innerHTML = "";
    
    for (const key in ifEvents) {
        const ife = ifEvents[key];
        const ewmae = ewmaEvents[key];
        
        const row = document.createElement("tr");
        
        // Event ID
        const tdId = document.createElement("td");
        tdId.textContent = `#${ife.event_id}`;
        tdId.style.fontWeight = "bold";
        row.appendChild(tdId);
        
        // Type
        const tdType = document.createElement("td");
        tdType.textContent = cleanAnomalyName(ife.type);
        row.appendChild(tdType);
        
        // Trigger
        const tdTime = document.createElement("td");
        tdTime.textContent = ife.start_time;
        tdTime.style.color = "var(--color-text-muted)";
        row.appendChild(tdTime);
        
        // Duration
        const tdDur = document.createElement("td");
        tdDur.textContent = `${ife.duration_mins} min`;
        row.appendChild(tdDur);
        
        // Isolation Forest Detection
        const tdIfDet = document.createElement("td");
        tdIfDet.innerHTML = ife.detected 
            ? `<span class="table-badge detected">✓ Detected</span>` 
            : `<span class="table-badge missed">✗ Missed</span>`;
        row.appendChild(tdIfDet);
        
        // IF Latency
        const tdIfLat = document.createElement("td");
        tdIfLat.innerHTML = ife.detected 
            ? `<span class="table-badge latency">${ife.latency_mins} min</span>` 
            : `-`;
        row.appendChild(tdIfLat);
        
        // EWMA Detection
        const tdEwmaDet = document.createElement("td");
        tdEwmaDet.innerHTML = ewmae.detected 
            ? `<span class="table-badge detected">✓ Detected</span>` 
            : `<span class="table-badge missed">✗ Missed</span>`;
        row.appendChild(tdEwmaDet);
        
        // EWMA Latency
        const tdEwmaLat = document.createElement("td");
        tdEwmaLat.innerHTML = ewmae.detected 
            ? `<span class="table-badge latency">${ewmae.latency_mins} min</span>` 
            : `-`;
        row.appendChild(tdEwmaLat);
        
        // Summary comparison
        const tdSummary = document.createElement("td");
        if (ife.detected && ewmae.detected) {
            if (ife.latency_mins < ewmae.latency_mins) {
                tdSummary.innerHTML = `<strong>ML is faster</strong> by ${ewmae.latency_mins - ife.latency_mins}m`;
                tdSummary.style.color = "var(--color-cyan)";
            } else if (ife.latency_mins > ewmae.latency_mins) {
                tdSummary.innerHTML = `<strong>SPC is faster</strong> by ${ife.latency_mins - ewmae.latency_mins}m`;
                tdSummary.style.color = "var(--color-magenta)";
            } else {
                tdSummary.textContent = "Tie (Equal latency)";
            }
        } else if (ife.detected && !ewmae.detected) {
            tdSummary.textContent = "Only ML detected";
            tdSummary.style.color = "var(--color-cyan)";
        } else if (!ife.detected && ewmae.detected) {
            tdSummary.textContent = "Only SPC detected";
            tdSummary.style.color = "var(--color-magenta)";
        } else {
            tdSummary.textContent = "Both missed";
            tdSummary.style.color = "var(--color-red)";
        }
        row.appendChild(tdSummary);
        
        tbody.appendChild(row);
    }
}

function cleanAnomalyName(name) {
    return name
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase())
        .replace('Temp', 'Temperature')
        .replace('Humid', 'Humidity');
}

// ----------------------------------------------------
// Chart.js Rendering Logic
// ----------------------------------------------------

function filterDataByRange() {
    const indices = [];
    const n = parsedData.timestamps.length;
    const stepsPerDay = 144;
    
    if (currentTimeRange === 'all') {
        for (let i = 0; i < n; i++) indices.push(i);
    } else if (currentTimeRange === 'week1') {
        for (let i = 0; i < stepsPerDay * 7; i++) indices.push(i);
    } else if (currentTimeRange === 'week2') {
        for (let i = stepsPerDay * 7; i < stepsPerDay * 14; i++) indices.push(i);
    } else if (currentTimeRange === 'week3') {
        for (let i = stepsPerDay * 14; i < stepsPerDay * 21; i++) indices.push(i);
    } else if (currentTimeRange === 'week4') {
        for (let i = stepsPerDay * 21; i < n; i++) indices.push(i);
    } else if (currentTimeRange === 'anomalies') {
        // Zoom on Day 11 to 14 (collective ventilation failure) or Event 4 hotspot
        const start = stepsPerDay * 11;
        const end = stepsPerDay * 15;
        for (let i = start; i < end; i++) indices.push(i);
    }
    return indices;
}

function initMainChart() {
    const ctx = document.getElementById('climateChart').getContext('2d');
    
    // Destroy previous instance
    if (mainChart) mainChart.destroy();
    
    const indices = filterDataByRange();
    const timestamps = indices.map(i => parsedData.timestamps[i]);
    const values = indices.map(i => parsedData[currentMetric][i]);
    
    // Annotation layers (Anomalies)
    const gtFlags = indices.map(i => parsedData.is_anomaly[i] === 1 ? values[indices.indexOf(i)] : null);
    const ifFlags = indices.map(i => iforestPredictions[i] === 1 ? values[indices.indexOf(i)] : null);
    const ewmaFlags = indices.map(i => ewmaPredictions[i] === 1 ? values[indices.indexOf(i)] : null);
    
    let datasetLabel = currentMetric === 'temperature' ? 'Temperature (°C)' : 'Humidity (%)';
    let lineColor = currentMetric === 'temperature' ? '#f97316' : '#3b82f6';
    
    const datasets = [
        {
            label: datasetLabel,
            data: values,
            borderColor: lineColor,
            borderWidth: 2,
            pointRadius: 0,
            fill: false,
            tension: 0.1
        }
    ];
    
    // Add overlays if checkboxes are checked
    if (document.getElementById('show-gt').checked) {
        datasets.push({
            label: 'Ground Truth Anomaly',
            data: gtFlags,
            borderColor: 'var(--color-red)',
            backgroundColor: 'rgba(239, 68, 68, 0.4)',
            pointRadius: 6,
            pointHoverRadius: 8,
            showLine: false,
            pointStyle: 'circle'
        });
    }
    
    if (document.getElementById('show-if').checked) {
        datasets.push({
            label: 'Isolation Forest Flag',
            data: ifFlags,
            borderColor: 'var(--color-cyan)',
            backgroundColor: 'transparent',
            pointRadius: 8,
            pointHoverRadius: 10,
            borderWidth: 1.5,
            showLine: false,
            pointStyle: 'rectRot'
        });
    }
    
    if (document.getElementById('show-ewma').checked) {
        datasets.push({
            label: 'EWMA Flag',
            data: ewmaFlags,
            borderColor: 'var(--color-magenta)',
            backgroundColor: 'transparent',
            pointRadius: 8,
            pointHoverRadius: 10,
            borderWidth: 1.5,
            showLine: false,
            pointStyle: 'triangle'
        });
    }
    
    // Special rendering for Auxiliary (Light + Soil)
    if (currentMetric === 'auxiliary') {
        datasets.length = 0; // Clear
        datasets.push({
            label: 'Light (lux)',
            data: indices.map(i => parsedData.light[i]),
            borderColor: '#f59e0b',
            borderWidth: 1.5,
            pointRadius: 0,
            yAxisID: 'y-light'
        });
        datasets.push({
            label: 'Soil Moisture (%)',
            data: indices.map(i => parsedData.soil_moisture[i]),
            borderColor: '#10b981',
            borderWidth: 2,
            pointRadius: 0,
            yAxisID: 'y-soil'
        });
        
        // Add ground truth flags on soil moisture for event 5
        if (document.getElementById('show-gt').checked) {
            datasets.push({
                label: 'Ground Truth Anomaly',
                data: indices.map(i => parsedData.is_anomaly[i] === 1 ? parsedData.soil_moisture[i] : null),
                borderColor: 'var(--color-red)',
                backgroundColor: 'rgba(239, 68, 68, 0.4)',
                pointRadius: 6,
                showLine: false,
                yAxisID: 'y-soil'
            });
        }
    }
    
    const scalesConfig = currentMetric === 'auxiliary' ? {
        x: {
            type: 'time',
            time: { parser: false, tooltipFormat: 'MMM d, HH:mm' },
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: 'var(--color-text-muted)' }
        },
        'y-light': {
            type: 'linear',
            position: 'left',
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: 'var(--color-text-muted)' },
            title: { display: true, text: 'Light (lux)', color: '#f59e0b' }
        },
        'y-soil': {
            type: 'linear',
            position: 'right',
            grid: { drawOnChartArea: false },
            ticks: { color: 'var(--color-text-muted)' },
            title: { display: true, text: 'Soil Moisture (%)', color: '#10b981' }
        }
    } : {
        x: {
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: 'var(--color-text-muted)', maxTicksLimit: 12 }
        },
        y: {
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: 'var(--color-text-muted)' }
        }
    };

    mainChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: timestamps.map(t => t.toLocaleTimeString([], {month: 'short', day: 'numeric', hour: '2-digit', minute:'2-digit'})),
            datasets: datasets
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    labels: { color: '#fff', font: { family: 'var(--font-primary)' } }
                },
                tooltip: {
                    mode: 'index',
                    intersect: false,
                    backgroundColor: 'rgba(15, 23, 42, 0.95)',
                    titleColor: '#fff',
                    bodyColor: '#e2e8f0',
                    borderColor: 'var(--border-glass)',
                    borderWidth: 1
                }
            },
            scales: scalesConfig
        }
    });
}

function initEwmaChart() {
    const canvas = document.getElementById('ewmaControlChart');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    if (ewmaChart) ewmaChart.destroy();
    
    const indices = filterDataByRange();
    const timestamps = indices.map(i => parsedData.timestamps[i]);
    
    let resData, ewmaData, uclData, lclData, label;
    if (activeEwmaSubChart === 'temperature') {
        resData = indices.map(i => parsedData.temp_residual[i]);
        ewmaData = indices.map(i => ewmaTempValues[i]);
        uclData = indices.map(i => ewmaUclTemp[i]);
        lclData = indices.map(i => ewmaLclTemp[i]);
        label = 'Temperature Residual (Actual - Diurnal Mean)';
    } else {
        resData = indices.map(i => parsedData.humid_residual[i]);
        ewmaData = indices.map(i => ewmaHumidValues[i]);
        uclData = indices.map(i => ewmaUclHumid[i]);
        lclData = indices.map(i => ewmaLclHumid[i]);
        label = 'Humidity Residual (Actual - Diurnal Mean)';
    }
    
    ewmaChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: timestamps.map(t => t.toLocaleTimeString([], {month: 'short', day: 'numeric', hour: '2-digit', minute:'2-digit'})),
            datasets: [
                {
                    label: 'EWMA Statistic',
                    data: ewmaData,
                    borderColor: 'var(--color-magenta)',
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: false,
                    z: 5
                },
                {
                    label: 'Upper Control Limit (UCL)',
                    data: uclData,
                    borderColor: 'rgba(239, 68, 68, 0.7)',
                    borderDash: [5, 5],
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false
                },
                {
                    label: 'Lower Control Limit (LCL)',
                    data: lclData,
                    borderColor: 'rgba(239, 68, 68, 0.7)',
                    borderDash: [5, 5],
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: false
                },
                {
                    label: 'Residuals (Raw Devs)',
                    data: resData,
                    borderColor: 'rgba(255, 255, 255, 0.12)',
                    borderWidth: 1,
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: 'var(--color-text-muted)' } }
            },
            scales: {
                x: { grid: { color: 'rgba(255, 255, 255, 0.04)' }, ticks: { color: 'var(--color-text-muted)', maxTicksLimit: 8 } },
                y: { grid: { color: 'rgba(255, 255, 255, 0.04)' }, ticks: { color: 'var(--color-text-muted)' } }
            }
        }
    });
}

function initDistChart() {
    const canvas = document.getElementById('scoreDistChart');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    if (distChart) distChart.destroy();
    
    // Generate histograms of Isolation Forest anomaly scores
    const scores = parsedData.iforest_score;
    const bins = 25;
    const histogram = new Array(bins).fill(0);
    const binEdges = [];
    
    const min = 0;
    const max = 1;
    const step = (max - min) / bins;
    
    for (let i = 0; i < bins; i++) {
        binEdges.push((min + i * step).toFixed(2));
    }
    
    scores.forEach(s => {
        const binIdx = Math.min(bins - 1, Math.floor((s - min) / step));
        histogram[binIdx]++;
    });
    
    // Highlight threshold region
    const contaminationIdx = Math.floor(scores.length * (1.0 - config.if_contamination));
    const sortedScores = [...scores].sort((a, b) => a - b);
    const scoreThreshold = sortedScores[contaminationIdx];
    const thresholdBinIdx = Math.floor((scoreThreshold - min) / step);
    
    const backgroundColors = histogram.map((val, idx) => {
        return idx >= thresholdBinIdx ? 'rgba(0, 240, 255, 0.65)' : 'rgba(255, 255, 255, 0.1)';
    });
    
    distChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: binEdges,
            datasets: [{
                label: 'Number of Samples',
                data: histogram,
                backgroundColor: backgroundColors,
                borderWidth: 0
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: { callbacks: { title: (tooltipItems) => `Score: ~${tooltipItems[0].label}` } }
            },
            scales: {
                x: {
                    title: { display: true, text: 'Anomaly Score (Higher = More Isolated/Anomalous)', color: 'var(--color-text-muted)' },
                    grid: { display: false },
                    ticks: { color: 'var(--color-text-muted)' }
                },
                y: {
                    title: { display: true, text: 'Sample Count', color: 'var(--color-text-muted)' },
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: 'var(--color-text-muted)' }
                }
            }
        }
    });
}

// ----------------------------------------------------
// UI Interaction Handlers
// ----------------------------------------------------

function setChartMetric(metric) {
    currentMetric = metric;
    
    document.querySelectorAll('.chart-tab').forEach(btn => btn.classList.remove('active'));
    
    if (metric === 'temperature') document.getElementById('chart-btn-temp').classList.add('active');
    else if (metric === 'humidity') document.getElementById('chart-btn-humid').classList.add('active');
    else if (metric === 'auxiliary') document.getElementById('chart-btn-other').classList.add('active');
    
    initMainChart();
}

function handleTimeRangeChange() {
    currentTimeRange = document.getElementById('time-range').value;
    initMainChart();
    if (activeTab === 'models') initEwmaChart();
}

function toggleOverlay() {
    initMainChart();
}

function setEwmaSubChart(metric) {
    activeEwmaSubChart = metric;
    document.querySelectorAll('.chart-tab-sub').forEach(btn => btn.classList.remove('active'));
    document.getElementById(`ewma-sub-${metric}`).classList.add('active');
    initEwmaChart();
}

// Slider update hooks
function updateIforestContamination(val) {
    document.getElementById('val-contamination').textContent = parseFloat(val).toFixed(1);
    config.if_contamination = parseFloat(val) / 100.0;
    
    runSimulation();
    updateDashboard();
    initMainChart();
    if (activeTab === 'models') initDistChart();
}

function updateEwmaL(val) {
    document.getElementById('val-ewma-l').textContent = parseFloat(val).toFixed(2);
    config.ewma_l = parseFloat(val);
    
    runSimulation();
    updateDashboard();
    initMainChart();
    if (activeTab === 'models') initEwmaChart();
}

function updateEwmaLambda(val) {
    document.getElementById('val-ewma-lambda').textContent = parseFloat(val).toFixed(2);
    config.ewma_lambda = parseFloat(val);
    
    runSimulation();
    updateDashboard();
    initMainChart();
    if (activeTab === 'models') initEwmaChart();
}
