# Proactive Network Health Monitoring and Outage Prediction Using AI

## Overview

This project predicts potential telecom network outages using machine learning on KPI (Key Performance Indicator) time-series data. It helps identify network anomalies early, enabling proactive maintenance and reducing service disruptions.

## Features

- Data preprocessing and feature engineering

- Network anomaly detection using KPI time-series data

- Class imbalance handling using SMOTE & Th

- Machine Learning models:
  - Random Forest

  - Logistic Regression

- Deep Learning model
  - LSTM (Long Short-Term Memory) for time-series prediction

- Threshold tuning for improved outage detection

- Model evaluation using Precision, Recall, F1-Score, and Confusion Matrix

- SHAP-based model explainability

- Visualization of prediction results
## Required Input Files

To run the project successfully, the following dataset files are required:

```
dataset/
│
├── data_real/
│   └── r*.txt
│
├── data_series/
│   └── s*.txt
│
├── data_real_incidents.txt
├── data_real_info.txt
└── data_series_info.txt
```

### Description of Input Files

| File/Folder | Description |
|-------------|-------------
| `data_real/` | KPI time-series containing real network anomalies. 
| `data_series/` | KPI time-series collected from the telecom network. 
| `data_real_incidents.txt` | Start and end timestamps of outage events used for label generation. |
| `data_real_info.txt` | Maps each real KPI file to its corresponding KPI type. 
| `data_series_info.txt` | Maps each KPI series file to its corresponding KPI type. 

> **Note:** Ensure that all the above files are placed inside the `dataset/` directory before running `main.py`.

## Sample Results

### Confusion Matrix
![Confusion Matrix](results/confusion_matrix.png)

### SHAP Feature Importance
![SHAP](results/shap_domain_contribution.png)

### Recall Comparison
![Recall Comparison](results/Recall_comparison.png)

### SMOTE Distribution
![SMOTE Distribution](results/smote_distribution.png)