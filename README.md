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