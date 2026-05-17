import subprocess
import threading
import time
import psutil
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import os

# Hardware Monitoring Variables
hardware_log = {'cpu': [], 'ram_mb': [], 'temp_c': []}
monitoring = True

def get_pi_temperature():
    try:
        # Standard Linux thermal zone (works natively on Raspberry Pi)
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            return float(f.read()) / 1000.0
    except:
        return 0.0

def monitor_hardware():
    while monitoring:
        hardware_log['cpu'].append(psutil.cpu_percent(interval=None))
        # RAM used in MB
        hardware_log['ram_mb'].append(psutil.virtual_memory().used / (1024 * 1024)) 
        hardware_log['temp_c'].append(get_pi_temperature())
        time.sleep(0.1) # Sample every 100ms

def main():
    global monitoring
    dataset_path = "dataset/" # CHANGE THIS to your dataset folder

    print("--- Starting Hardware Monitor ---")
    monitor_thread = threading.Thread(target=monitor_hardware)
    monitor_thread.start()

    print(f"--- Running C++ Inference Engine on {dataset_path} ---")
    # Execute the C++ application
    subprocess.run(["./build/test_app", dataset_path])

    # Stop hardware monitor
    monitoring = False
    monitor_thread.join()

    # --- 1. Analyze Hardware Metrics ---
    cpu_p50 = np.percentile(hardware_log['cpu'], 50)
    cpu_peak = np.max(hardware_log['cpu'])
    ram_p50 = np.percentile(hardware_log['ram_mb'], 50)
    ram_peak = np.max(hardware_log['ram_mb'])
    temp_max = np.max(hardware_log['temp_c'])

    # --- 2. Analyze Model Metrics ---
    df = pd.read_csv("evaluation_log.csv")
    
    # Latency Percentiles
    lat_p50 = np.percentile(df['latency_ms'], 50)
    lat_p99 = np.percentile(df['latency_ms'], 99)

    # Hierarchical Logic: Format True Labels
    # Convert true subclass labels (hungry, tired) into binary (cry=1, noise=0)
    df['true_is_cry'] = df['true_label'].apply(lambda x: 0 if x.lower() == 'noise' else 1)
    df['pred_is_cry'] = df['predicted_label'].apply(lambda x: 0 if x.lower() == 'noise' else 1)

    print("\n" + "="*50)
    print(" 📊 SYSTEM PERFORMANCE REPORT")
    print("="*50)
    print(f"[Latency] P50: {lat_p50:.2f} ms | P99: {lat_p99:.2f} ms")
    print(f"[CPU]     P50: {cpu_p50:.1f}% | Peak: {cpu_peak:.1f}%")
    print(f"[RAM]     P50: {ram_p50:.1f} MB | Peak: {ram_peak:.1f} MB")
    print(f"[Temp]    Peak: {temp_max:.1f} °C")

    print("\n" + "="*50)
    print(" 🤖 TASK 0: CRY DETECTION METRICS")
    print("="*50)
    print(f"Accuracy:  {accuracy_score(df['true_is_cry'], df['pred_is_cry']):.4f}")
    print(f"Precision: {precision_score(df['true_is_cry'], df['pred_is_cry'], zero_division=0):.4f}")
    print(f"Recall:    {recall_score(df['true_is_cry'], df['pred_is_cry'], zero_division=0):.4f}")
    print(f"F1-Score:  {f1_score(df['true_is_cry'], df['pred_is_cry'], zero_division=0):.4f}")

    print("\n" + "="*50)
    print(" 🎯 TASK 1: CLASSIFICATION METRICS (Cry files only)")
    print("="*50)
    
    # Filter only files that are actually cries AND were correctly detected as cries
    mask = (df['true_is_cry'] == 1) & (df['pred_is_cry'] == 1)
    df_class = df[mask]
    
    if len(df_class) > 0:
        # Lowercase everything to avoid case-mismatch errors
        true_classes = df_class['true_label'].str.lower()
        pred_classes = df_class['predicted_label'].str.lower()
        
        print(classification_report(true_classes, pred_classes, zero_division=0))
    else:
        print("No cries were successfully detected to classify.")

if __name__ == "__main__":
    main()