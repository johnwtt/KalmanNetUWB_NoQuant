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

def load_data_for_test(csv_path, mean, std):
    df = pd.read_csv(csv_path)
    Y = df[['x', 'y']].values
    X = df[['gt_x', 'gt_y']].values
    
    Y_norm = (Y - mean) / std
    return torch.FloatTensor(X), torch.FloatTensor(Y_norm), torch.FloatTensor(mean), torch.FloatTensor(std)

def main():
    # Load model architecture
    sys_model = CustomDatasetSysModel.build()
    kn = KalmanNetArch1(feature_set=["F1", "F3", "F4"])
    kn.NNBuild(sys_model, KNetArch1Args(use_cuda=False, n_batch=1, hidden_mult=10, n_gru_layers=1))
    
    # Load weights
    model_path = get_latest_model(directory=str(project_root), prefix="trained_kalmannet")
    if model_path is None or not Path(model_path).exists():
        print("Model weights not found.")
        return
    kn.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    kn.eval()
    
    # Load stats
    stats_path = Path("training_stats.json")
    if not stats_path.exists():
        print(f"Error: {stats_path} not found. Run training script first.")
        return
    with open(stats_path, "r") as f_stats:
        stats_dict = json.load(f_stats)
    mean = np.array(stats_dict["x_mean"])
    std = np.array(stats_dict["x_std"])
    
    # Files to test
    test_files = [Path("test4.csv"), Path("test5.csv")]
    
    print(f"{'File':<15} | {'RMSE (mm)':<10} | {'MAE (mm)':<10} | {'Avg Latency (ms)':<15}")
    print("-" * 60)
    
    with torch.no_grad():
        for f in test_files:
            if not f.exists(): continue
            gt_x, y_norm, m, s = load_data_for_test(f, mean, std)
            
            kn.init_hidden(batch_size=1)
            y_norm = y_norm.t().unsqueeze(0) # [1, dim, T]
            T = y_norm.shape[2]
            
            x0 = y_norm[:, :, 0].unsqueeze(-1)
            kn.InitSequence(x0, T=T)
            
            preds = []
            latencies = []
            for t in range(T):
                start = time.perf_counter()
                pred = kn(y_norm[:, :, t].unsqueeze(-1)).squeeze(-1)
                end = time.perf_counter()
                latencies.append((end - start) * 1000) # convert to ms
                preds.append(pred)
            
            preds = torch.stack(preds, dim=1).squeeze(0) # [T, 2]
            
            # Denormalize predictions
            # s and m are [2], preds is [T, 2]
            preds_phys = preds * s.view(1, 2) + m.view(1, 2)
            
            # Align lengths (KalmanNet predicts T steps for T inputs)
            # gt_x is [T, 2]
            err = torch.sqrt(torch.sum((preds_phys - gt_x)**2, dim=1))
            rmse = torch.sqrt(torch.mean(err**2))
            mae = torch.mean(err)
            avg_latency = np.mean(latencies)
            
            print(f"{f.name:<15} | {rmse:.2f}       | {mae:.2f}       | {avg_latency:.4f}")

if __name__ == "__main__":
    main()
