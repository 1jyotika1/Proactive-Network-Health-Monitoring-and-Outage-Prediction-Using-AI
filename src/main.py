from tkinter.tix import WINDOW
import pandas as pd 
import os
import matplotlib.pyplot as plt 
import numpy as np 
import shap 
#paths 
DATA_SERIES_PATH = "data_series"
DATA_REAL_PATH = "data_real"

def load_folder_txt(folder_path):
   data={} #initialize empty dictionary
   for file in sorted(os.listdir(folder_path)): #iterate over files in folder
      if(file.endswith(".txt")):
         file_path=os.path.join(folder_path, file) #build file path
         df=pd.read_csv(file_path, header=None) #read file
         data[file]= df #store dataframe in dictionary
   return data

#load Kpi time series data
series_data = load_folder_txt(DATA_SERIES_PATH)

#load real kpi data
real_data = load_folder_txt(DATA_REAL_PATH)

print(f"Loaded {len(series_data)} series files")
print(f"Loaded {len(real_data)} real data files") #print number of loaded files

#check one KPI time series data
sample_key = list(series_data.keys())[0] #get first key from series data
 #series_data is a dictionary where keys are filenames and values are pandas dataframes and this line will convert all keys to a list and retrieve the first key from that list.
print(sample_key)
print(series_data[sample_key].head()) #print first few rows of the sample KPI time series data
print(series_data[sample_key].shape) #print rows & columns of the sample KPI time series data
print(series_data[sample_key].tail()) #print last few rows of the sample KPI time series data
print(series_data[sample_key].describe()) #print statistical summary of the sample KPI time series data

df = series_data[sample_key].copy() 
df[["time", "KPI_value"]] = df[0].str.split(" ", expand=True) #split the single column into two columns: time and value

df["time"] = df["time"].astype(int) #convert time column to integer
df["KPI_value"] = df["KPI_value"].astype(float) #convert KPI value column to float

df = df.drop(columns=[0]) #drop the original single column
print(df.head()) 
print(df.dtypes) #print data types of each column

#check missing/Abnormal values
print(df.isnull().sum()) #print count of missing values in each column
print(df.describe()) #print statistical summary 

#preprocess all KPI time series data
def preprocess_kpi_df(df):
   clean_df = df.copy() #create a copy of the dataframe to avoid modifying the original
   clean_df[["time", "KPI_value"]] = clean_df[0].str.split(" ", expand=True) #split the single column into two columns: time and value
  #Math, plotting, ML cannot work on strings
   clean_df["time"] = clean_df["time"].astype(int) #convert time column to integer
   clean_df["KPI_value"] = clean_df["KPI_value"].astype(float) #convert KPI value column to float
   clean_df = clean_df.drop(columns=[0]) #drop the original single column
   return clean_df

#create an empty dictionary to store preprocessed data
processed_series = {} 
for key, df in series_data.items(): #iterate over each key-value pair(each kpi file)in the series_data dictionary
   processed_series[key] = preprocess_kpi_df(df) #preprocess the dataframe and store it in the processed_series dictionary

print(len(processed_series)), "KPI SERIES PROCESSED" #print number of processed KPI series

#create a multi-variate KPI time-series dataframe
first_key = list(processed_series.keys())[0] #get the first key from the processed_series dictionary #convert all keys to a list and retrieve the first key from that list
merged_df = processed_series[first_key][["time"]].copy() #initialize merged_df with the time column from the first KPI dataframe
for key, df in processed_series.items():
   merged_df[key] = df["KPI_value"].values #add each KPI value column to the merged_df dataframe
print(merged_df.head()) #print first few rows of the merged dataframe
print(merged_df.shape) #print shape of the merged dataframe

#load & parse incident data
incidents = pd.read_csv(
   "data_real_incidents.txt",
   sep = " ",     #specify separator
   header = None ,
   names=["kpi_id", "start_idx", "end_idx"] #assign column names  
)

#convert incident indices to timestamps(seconds)
SAMPLE_INTERVAL = 300 #sample interval in seconds
incidents["start_time"] = incidents["start_idx"] * SAMPLE_INTERVAL #calculate start time in seconds
incidents["end_time"] = incidents["end_idx"] * SAMPLE_INTERVAL #calculate end time in seconds
print(incidents.head())

#add outage label to kpi time series dataframe
def label_outages(kpi_df, incident_df, kpi_name): #function to label outages in the kpi dataframe
   df = kpi_df.copy() #create a copy of the kpi dataframe to avoid modifying the original
   df["outage"] = 0 #initialize outage column with 0 (no outage)
   
   #select incidents related to the specific kpi
   kpi_incidents = incident_df[
      incident_df["kpi_id"] == kpi_name.replace(".txt", "") 
   ]
   for _, row in kpi_incidents.iterrows(): #iterate over each incident related to the kpi
      df.loc[
         (df["time"] >= row["start_time"]) & 
         (df["time"] <= row["end_time"]),"outage"
      ] = 1 #label outage period with 1

   return df 
   
#preprocess real kpi data
processed_real = {}

for key, df in real_data.items():
    processed_real[key] = preprocess_kpi_df(df)

print(processed_real.keys())
labeled_real_series = {}

for key, df in processed_real.items():
    labeled_real_series[key] = label_outages(df, incidents, key)
    labeled_r1 = labeled_real_series["r1.txt"]
print(labeled_r1["outage"].value_counts()) #print count of each label (0 and 1) in the outage column of r1.txt
print(labeled_r1[labeled_r1["outage"] == 1].head()) #print first few rows where outage label is 1

#merge outage labels into multi-variate kpi dataframe
outage_ref = labeled_real_series["r1.txt"][["time", "outage"]] #use r1.txt as reference for outage labels
final_df = merged_df.merge(outage_ref, on="time", how="left") #merge outage labels into merged_df based on time #on specifies the column to join on
final_df["outage"] = final_df["outage"].fillna(0).astype(int) #fill missing values with 0 and convert to integer
print(final_df.shape) 
print(final_df["outage"].value_counts()) #print count of each label (0 and 1) in the final dataframe
print(final_df.head()) #print first few rows of the final dataframe

#Feature engineering: add rolling mean and rolling std dev and spikes as features
WINDOW = int(5)
print("Rolling window size:", WINDOW, type(WINDOW))

kpi_columns = [col for col in final_df.columns if col not in ["time", "outage"]]

for col in kpi_columns:
    final_df[col] = pd.to_numeric(final_df[col], errors="coerce")  # safety
    final_df[f"{col}_roll_mean"] = final_df[col].rolling(window=WINDOW).mean()
    final_df[f"{col}_roll_std"] = final_df[col].rolling(window=WINDOW).std()
    final_df[f"{col}_diff"] = final_df[col].diff()

final_df = final_df.fillna(0)
print("Feature engineering completed.")
print(final_df.head())

#separate features and target variable (outage label) [x and y]
x = final_df.drop(columns=["outage", "time"]) #features
y = final_df["outage"] #target variable

print("x shape:", x.shape)
print("y shape:", y.shape) 
print(y.value_counts()) #print count of each label (0 and 1) in the target variable

#checking class imbalance
outage_counts = y.value_counts() #count of each label (0 and 1) in the target variable
print(outage_counts) 

print("outage ratio:") 
print(outage_counts / len(y)) 

# Time-aware train-test split

outage_indices = final_df[final_df["outage"] == 1].index #get indices of all outage instances
print("Total outage samples:", len(outage_indices)) #print total number of outage instances

train_outage_ratio = 0.7  # 70% outages in train, 30% in test
split_outage_idx = int(len(outage_indices) * train_outage_ratio) #calculate index to split outage instances

split_index = outage_indices[split_outage_idx]#get the actual index in the dataframe corresponding to the split point

print("Split index (time-aware):", split_index)

train_df = final_df.iloc[:split_index] #training set includes all data up to the split index
test_df = final_df.iloc[split_index:] #testing set includes all data after the split index

X_train = train_df.drop(columns=["outage", "time"])
y_train = train_df["outage"]

X_test = test_df.drop(columns=["outage", "time"])
y_test = test_df["outage"]

print("\nTrain outage distribution:\n", y_train.value_counts())
print("\nTest outage distribution:\n", y_test.value_counts())


#import smote for handling class imbalance
from imblearn.over_sampling import SMOTE 
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
print("Before SMOTE:")
print(y_train.value_counts())
print("\nAfter SMOTE:")
print(pd.Series(y_train_balanced).value_counts())

import numpy as np
import matplotlib.pyplot as plt

# Count values
before_counts = np.bincount(y_train)
after_counts = np.bincount(y_train_balanced)

# Convert to percentages
before_perc = before_counts / before_counts.sum() * 100
after_perc = after_counts / after_counts.sum() * 100

labels = ['Normal', 'Outage']
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(7,5))

bars1 = plt.bar(x - width/2, before_perc, width, label='Before SMOTE')
bars2 = plt.bar(x + width/2, after_perc, width, label='After SMOTE')

plt.ylabel('Percentage (%)')
plt.title('Class Distribution Before and After SMOTE')
plt.xticks(x, labels)
plt.legend()

# Add percentage values on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2,
                 height + 1,
                 f'{height:.1f}%',
                 ha='center',
                 va='bottom',
                 fontsize=9,
               fontweight='bold')

plt.ylim(0, 110)
plt.tight_layout()
plt.show()
#train baseline model: Logistic Regression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

log_reg = LogisticRegression(
   max_iter=1000,
   class_weight= "balanced",
   solver= "liblinear"
   ) #initialize logistic regression model with balanced class weights

log_reg.fit(X_train, y_train) #train model on balanced training data
y_prob_lr = log_reg.predict_proba(X_test)[:, 1]

THRESHOLD = 0.4  
y_pred_lr = (y_prob_lr >= THRESHOLD).astype(int)

print("Logistic Regression (Imbalance-handled)")
print("Threshold:", THRESHOLD)
print(classification_report(y_test, y_pred_lr, digits=4))
print(confusion_matrix(y_test, y_pred_lr))


#Logistic Regression Feature Importance
feature_names = X_train_balanced.columns #get feature names from training data
log_coefficients = log_reg.coef_[0] #print coefficients of the logistic regression model
lr_feature_importance = pd.DataFrame({
   "feature": feature_names,
   "coefficient": log_coefficients,
   "abs_coefficient": np.abs(log_coefficients)
})

lr_feature_importance = lr_feature_importance.sort_values(by="abs_coefficient", ascending=False) #sort features by absolute coefficient value(most important KPIS first)
print("\nTop 15 Logistic Regression Features:\n", lr_feature_importance.head(15))

#train baseline model: Random Forest Classifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
rf_model = RandomForestClassifier(n_estimators= 200 ,
                                  max_depth= None,
                                  random_state= 42,
                                  n_jobs= -1
                                  )
rf_model.fit(X_train_balanced, y_train_balanced) #train model on balanced training data
#predmake predictions on test set X_test = unseen data , y_pred_rf = model predictions
y_pred_rf = rf_model.predict(X_test)
print("\nRandom Forest Classifier Accuracy:", accuracy_score(y_test, y_pred_rf)) 
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

#Random Forest Feature Importance
rf_importance = rf_model.feature_importances_ #get feature importances from the random forest model
rf_feature_importance = pd.DataFrame({
   "feature": X_train_balanced.columns,
   "importance": rf_importance
}).sort_values(by="importance", ascending=False) #sort features by importance (most important KPIS first)
print("\nTop 15 Random Forest Features:\n", rf_feature_importance.head(15))

#threshold tuning for Random Forest Classifier
y_proba_rf = rf_model.predict_proba(X_test)[:,1] #get predicted probabilities for the positive class (outage)
print("Sample predicted probabilities:", y_proba_rf[:10]) #print first 10 predicted probabilities

threshold = 0.3 #set custom threshold
y_pred_rf_thresh = (y_proba_rf >= threshold).astype(int) #apply threshold to get binary predictions

from sklearn.metrics import classification_report, confusion_matrix

print("Threshold:", threshold)
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf_thresh))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf_thresh))

for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
   y_pred = (y_proba_rf >= t).astype(int)
   print(f"\nThreshold: {t}")
   print(confusion_matrix(y_test, y_pred))
   
#final threshold selection
FINAL_THRESHOLD = 0.5

y_pred_rf_final = (y_proba_rf >= FINAL_THRESHOLD).astype(int)

import seaborn as sns
# Compute confusion matrix
cm = confusion_matrix(y_test, y_pred_rf_final)

# Plot
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Outage"],
    yticklabels=["Normal", "Outage"]
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Random Forest Confusion Matrix (After Threshold Tuning)")
plt.tight_layout()
plt.show()

print("Final Threshold:", FINAL_THRESHOLD)
print("\nFinal Classification Report:\n", classification_report(y_test, y_pred_rf_final))
print("\nFinal Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf_final))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import recall_score

# Get probability predictions (NOT class predictions)
y_probs = rf_model.predict_proba(X_test)[:,1]

thresholds = np.arange(0.05, 0.95, 0.05)
recalls = []

for t in thresholds:
    y_pred = (y_probs >= t).astype(int)
    r = recall_score(y_test, y_pred)
    recalls.append(r)

# Plot
plt.figure(figsize=(8,5))
plt.plot(thresholds, recalls, marker='o')
plt.xlabel("Decision Threshold")
plt.ylabel("Recall (Outage Detection)")
plt.title("Recall vs Threshold for Outage Prediction")
plt.grid(True)
plt.show()
#visualization 
models = ["Logistic Regression", "Random Forest"]
recall_scores = [0.60, 1.00]  

x = np.arange(len(models))  # [0, 1]

plt.figure(figsize=(6,4))
bars = plt.bar(models, recall_scores, width=0.5)

plt.ylabel("Recall (Outage Class)")
plt.title("Outage Detection Recall Comparison")

plt.ylim(0, 1.05)

# annotate bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.02,
        f"{height:.2f}",
        ha="center",
        va="bottom",
        fontweight='bold'
    )

plt.tight_layout()
plt.show()

plt.figure(figsize=(6,4))
# ---------------- SHAP Explainability (Random Forest) ----------------
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------- SAMPLE TEST DATA ----------------
X_shap = X_test.sample(n=200, random_state=42)

# ---------------- SHAP EXPLAINER ----------------
explainer = shap.Explainer(rf_model, X_train)
shap_values = explainer(X_shap)

print("SHAP values computed")

# Use outage class (class 1)
shap_df = pd.DataFrame(
    shap_values.values[:, :, 1],
    columns=X_shap.columns
)

# ---------------- KPI → DOMAIN MAPPING ----------------
def get_domain(feature_name):

    # Extract s-number
    import re
    match = re.search(r's(\d+)', feature_name)

    if match:
        num = int(match.group(1))

        if 1 <= num <= 10:
            return "Internet"
        elif 11 <= num <= 30:
            return "Sessions"
        elif 31 <= num <= 40:
            return "VPN"
        elif 41 <= num <= 50:
            return "Downstream"

    return "Other"


# Create domain column mapping
domain_map = {col: get_domain(col) for col in shap_df.columns}

# ---------------- AGGREGATE SHAP BY DOMAIN ----------------
domain_importance = {}

for feature in shap_df.columns:
    domain = domain_map[feature]
    importance = shap_df[feature].abs().mean()

    if domain not in domain_importance:
        domain_importance[domain] = 0

    domain_importance[domain] += importance

domain_importance = pd.Series(domain_importance).sort_values(ascending=True)

print("\nDomain Importance:")
print(domain_importance)

# ---------------- PLOT DOMAIN IMPORTANCE ----------------
plt.figure(figsize=(7,5))
domain_importance.plot(kind="barh")
plt.xlabel("Total Mean |SHAP Value|")
plt.ylabel("Network Domain")
plt.title("Network Domain Contribution to Outage Prediction")
plt.tight_layout()
plt.show()
#KPI MAPPING 
#step 1 : add kpi mapping dictionary 
kpi_type_map = {
   "internet": [f"s{i}.txt" for i in range(1,11)],
   "sessions": [f"s{i}.txt" for i in range(11,31)],
   "vpn": [f"s{i}.txt" for i in range(31,41)],
   "downstream": [f"s{i}.txt" for i in range(41,51)]
}

#step 2: function to map features to kpi types
def map_feature_to_kpi(feature_name):
   base_kpi = feature_name.split("_")[0] #extract base kpi name from feature name
   for kpi_type, kpi_list in kpi_type_map.items():
      if base_kpi in kpi_list:
         return kpi_type
   return "unknown"

#step 3: apply mapping to random forest feature importance
rf_feature_importance["kpi_type"] = rf_feature_importance["feature"].apply(map_feature_to_kpi)
print("\nKPI-wise importance contribution:")
domain_importance = (
   rf_feature_importance
   .groupby("kpi_type")["importance"]
   .sum()
   .sort_values(ascending=False)
)

print(domain_importance)
# Domain-wise importance values
domains = domain_importance.index.tolist()
importance = domain_importance.values.tolist()

plt.figure(figsize=(7,4))
plt.barh(domains, importance)
plt.xlabel("Importance Score")
plt.title("KPI Domain Contribution to Network Outage Prediction")
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt

# KPI importance values (your SHAP domain aggregation)
kpi_importance = {
    "downstream": 0.017218,
    "internet": 0.017401,
    "vpn": 0.063375,
    "sessions": 0.902006
}

names = list(kpi_importance.keys())
values = list(kpi_importance.values())

plt.figure(figsize=(8,4))
bars = plt.barh(names, values)

# ---- ADD SMART LABELS ----
for bar, name, value in zip(bars, names, values):
    y = bar.get_y() + bar.get_height()/2
    
    # Large bar → write inside
    if name == "sessions":
        plt.text(value + (0.02* max(values)), y,
                 f"{value:.3f}",
                 va='center',
                 ha='left',
                 color='black',
                 fontsize=10)
                   

    # Medium bar → write outside
    elif name == "vpn":
        plt.text(value + 0.01, y,
                 f"{value:.3f}",
                 va='center',
                 ha='left',
                 color='black',
                 fontsize=10)
                 

    # Small bars → shift far right so they don't overlap labels
    else:  # internet & downstream
        plt.text(value + 0.015, y,
                 f"{value:.3f}",
                 va='center',
                 ha='left',
                 color='black',
                 fontsize=10)

plt.xlabel("Importance Score")
plt.title("KPI Domain Contribution to Network Outage Prediction")
plt.xlim(0, 1.0)
plt.tight_layout()
plt.show()

#prepare data for time series models (LSTM)
ts_df = final_df.sort_values("time").reset_index(drop=True)

FEATURE_COLS = [c for c in ts_df.columns if c.startswith("s")]
TARGET_COL = "outage"

print("Total outages in full dataset:", ts_df["outage"].sum())
 
# ==============================
# LSTM TIME SERIES MODEL (Stable Version)
# ==============================

from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
from keras.models import Sequential
from keras.layers import LSTM, Dense
import tensorflow as tf

tf.keras.backend.clear_session()

# ------------------------------
# 1. Sort Data by Time
# ------------------------------
ts_df = final_df.sort_values("time").reset_index(drop=True)

FEATURE_COLS = [c for c in ts_df.columns if c.startswith("s")]
TARGET_COL = "outage"

print("Total outages in dataset:", ts_df[TARGET_COL].sum())

# ------------------------------
# 2. Create Sliding Window
# ------------------------------
WINDOW_SIZE = 2

def create_sliding_window(df, feature_cols, target_col, window_size):
    X_seq = []
    y_seq = []
    
    for i in range(len(df) - window_size):
        X_seq.append(df[feature_cols].iloc[i:i+window_size].values)
        y_seq.append(df[target_col].iloc[i+window_size])
        
    return np.array(X_seq), np.array(y_seq)

X_seq, y_seq = create_sliding_window(
    ts_df,
    FEATURE_COLS,
    TARGET_COL,
    WINDOW_SIZE
)

print("Sequence shape:", X_seq.shape)
print("Target shape:", y_seq.shape)

# ------------------------------
# 3. Time-aware Split (70-30)
# ------------------------------
split_ratio = 0.7
split_idx = int(len(X_seq) * split_ratio)

X_train_seq = X_seq[:split_idx]
y_train_seq = y_seq[:split_idx]

X_test_seq = X_seq[split_idx:]
y_test_seq = y_seq[split_idx:]

print("Train seq:", X_train_seq.shape)
print("Test seq:", X_test_seq.shape)

print("Train outage count:", np.sum(y_train_seq))
print("Test outage count:", np.sum(y_test_seq))

# ------------------------------
# 4. Scale Features
# ------------------------------
scaler = MinMaxScaler()

n_timesteps = X_train_seq.shape[1]
n_features = X_train_seq.shape[2]

X_train_reshaped = X_train_seq.reshape(-1, n_features)
X_test_reshaped = X_test_seq.reshape(-1, n_features)

X_train_scaled = scaler.fit_transform(X_train_reshaped)
X_test_scaled = scaler.transform(X_test_reshaped)

X_train_seq = X_train_scaled.reshape(-1, n_timesteps, n_features)
X_test_seq = X_test_scaled.reshape(-1, n_timesteps, n_features)

# ------------------------------
# 5. Compute Class Weights
# ------------------------------
print("Unique classes in training:", np.unique(y_train_seq))

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train_seq),
    y=y_train_seq
)

class_weight_dict = dict(zip(np.unique(y_train_seq), class_weights))
print("Class weights:", class_weight_dict)

# ------------------------------
# 6. Build Lightweight LSTM
# ------------------------------
model = Sequential([
    LSTM(8, input_shape=(WINDOW_SIZE, n_features)),  # small for stability
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ------------------------------
# 7. Train Model
# ------------------------------
history = model.fit(
    X_train_seq,
    y_train_seq,
    epochs=2,
    batch_size=2,
    validation_split=0.1,
    class_weight=class_weight_dict,
    verbose=1
)

# ------------------------------
# 8. Evaluate Model
# ------------------------------
y_pred_prob = model.predict(X_test_seq)
y_pred_lstm = (y_pred_prob >= 0.5).astype(int)

print("\nClassification Report (LSTM):")
print(classification_report(y_test_seq, y_pred_lstm))

print("Confusion Matrix:")
print(confusion_matrix(y_test_seq, y_pred_lstm))