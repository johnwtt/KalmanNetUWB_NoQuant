import sys
from pathlib import Path
import pandas as pd
import torch
import numpy as np
import json
import time

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from algos.kalmannet.kalmannet_arch1 import KalmanNetArch1, KNetArch1Args
from algos.kalmannet.custom_dataset_sysmodel import CustomDatasetSysModel
from scripts.model_utils import get_latest_model

def main():
    # 1. Load stats
    stats_path = Path("training_stats.json")
    if not stats_path.exists():
        print(f"Error: {stats_path} not found. Run training script first.")
        return
    with open(stats_path, "r") as f_stats:
        stats_dict = json.load(f_stats)
    mean = np.array(stats_dict["x_mean"])
    std = np.array(stats_dict["x_std"])
    
    # 2. Load model from Test1 new para
    sys_model = CustomDatasetSysModel.build()
    kn = KalmanNetArch1(feature_set=["F1", "F3", "F4"])
    kn.NNBuild(sys_model, KNetArch1Args(use_cuda=False, n_batch=1, hidden_mult=10, n_gru_layers=1))
    
    model_path = get_latest_model(directory=str(project_root), prefix="trained_kalmannet")
    if model_path is None or not Path(model_path).exists():
        print("Model weights not found.")
        return
    kn.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    kn.eval()
    
    # 3. Test files (include both original and scrambled)
    test_files = [
        Path("test4.csv"), Path("test5.csv"),
      ]
    
    for f_path in test_files:
        if not f_path.exists():
            print(f"Skipping {f_path.name} (not found)")
            continue
            
        print(f"\n--- Predictions for {f_path.name} ---")
        df = pd.read_csv(f_path)
        timestamps = df['timestamp'].values
        raw_coords = df[['x', 'y']].values
        
        # Normalize observations for model input
        y_norm = (raw_coords - mean) / std
        y_tensor = torch.FloatTensor(y_norm).t().unsqueeze(0) # [1, 2, T]
        T = y_tensor.shape[2]
        
        # Inference
        kn.init_hidden(batch_size=1)
        x0 = y_tensor[:, :, 0].unsqueeze(-1)
        kn.InitSequence(x0, T=T)
        
        latencies = []
        preds_phys_list = []
        
        with torch.no_grad():
            for t in range(T):
                yt = y_tensor[:, :, t].unsqueeze(-1)
                
                start = time.perf_counter()
                pred = kn(yt).squeeze(-1)
                end = time.perf_counter()
                
                latency = (end - start) * 1000 # ms
                latencies.append(latency)
                preds_phys_list.append(pred.numpy() * std + mean)
            
            preds_phys = np.array(preds_phys_list) # [T, 1, 2]
            
        # 4. Print output in requested format: (timestamp, raw_coordinate, predicted_coordinate, latency)
        print(f"{'Timestamp':<20} | {'Raw (X, Y)':<25} | {'Predicted (X, Y)':<25} | {'Latency (ms)':<15}")
        print("-" * 90)
        
        # Print all lines
        for i in range(len(timestamps)):
            ts = timestamps[i]
            raw = f"({float(raw_coords[i,0]):.2f}, {float(raw_coords[i,1]):.2f})"
            pred = f"({float(preds_phys[i,0,0]):.2f}, {float(preds_phys[i,0,1]):.2f})"
            lat = f"{latencies[i]:.4f}"
            print(f"{ts:<20.6f} | {raw:<25} | {pred:<25} | {lat:<15}")

if __name__ == "__main__":
    main()
