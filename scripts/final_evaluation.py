import sys
from pathlib import Path
import pandas as pd
import torch
import numpy as np
import json
import time
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from algos.kalmannet.kalmannet_arch1 import KalmanNetArch1, KNetArch1Args
from algos.kalmannet.custom_dataset_sysmodel import CustomDatasetSysModel
from scripts.model_utils import get_latest_model

def load_test_data(csv_path, mean, std):
    df = pd.read_csv(csv_path)
    Y_raw = df[['x', 'y']].values
    
    if 'gt_x' in df.columns and 'gt_y' in df.columns:
        X_gt = df[['gt_x', 'gt_y']].values
    else:
        X_gt = None
        
    Y_norm = (Y_raw - mean) / std
    return torch.FloatTensor(Y_norm), X_gt, Y_raw

def evaluate_and_plot():
    device = torch.device('cpu')
    
    # 1. Load stats
    stats_path = Path("training_stats.json")
    if not stats_path.exists():
        print(f"Error: {stats_path} not found.")
        return
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    X_mean = np.array(stats['x_mean'])
    X_std = np.array(stats['x_std'])
    
    # 2. Initialize model with same params as training
    sys_model = CustomDatasetSysModel.build()
    kn = KalmanNetArch1(feature_set=["F1", "F2", "F3", "F4"])
    kn.NNBuild(sys_model, KNetArch1Args(
        use_cuda=False, 
        n_batch=1, 
        hidden_mult=128, 
        n_gru_layers=2, 
        enable_nan_guards=True, 
        kgain_sigmoid=True
    ))
    
    model_path = get_latest_model(directory=str(project_root), prefix="trained_kalmannet")
    if model_path is None or not Path(model_path).exists():
        print("Model weights not found.")
        return
        
    kn.load_state_dict(torch.load(model_path, map_location=device))
    kn.eval()
    
    test_files = [Path("test4.csv"), Path("test5.csv")]
    
    for f_path in test_files:
        if not f_path.exists():
            print(f"Skipping {f_path.name}")
            continue
            
        print(f"\nEvaluating {f_path.name}...")
        Y_norm, X_gt, Y_raw = load_test_data(f_path, X_mean, X_std)
        T = Y_norm.shape[0]
        
        all_latencies = []

        def run_inference(init_x, observations):
            chunk_T = observations.shape[0]
            kn.init_hidden(batch_size=1)
            kn.InitSequence(init_x, T=chunk_T)
            p_list = []
            for t in range(chunk_T):
                yt = observations[t].view(1, 2, 1)
                start = time.perf_counter()
                pred = kn(yt).squeeze(-1)
                end = time.perf_counter()
                all_latencies.append((end - start) * 1000)
                p_list.append(pred.detach().numpy())
            return np.array(p_list).squeeze()

        # Full trajectory
        preds_full = run_inference(Y_norm[0].view(1, 2, 1), Y_norm)
        preds_phys_full = preds_full * X_std + X_mean
        
        # Chunked (like training)
        chunk_len = 50
        preds_chunked_list = []
        for i in range(0, T, chunk_len):
            end_idx = min(i + chunk_len, T)
            if X_gt is not None:
                x0_chunk = (X_gt[i] - X_mean) / X_std
                x0_chunk = torch.FloatTensor(x0_chunk).view(1, 2, 1)
            else:
                x0_chunk = Y_norm[i].view(1, 2, 1)
                
            p_chunk = run_inference(x0_chunk, Y_norm[i:end_idx])
            if p_chunk.ndim == 1: p_chunk = p_chunk.reshape(1, 2)
            preds_chunked_list.append(p_chunk)
        
        preds_chunked = np.concatenate(preds_chunked_list, axis=0)
        preds_phys_chunked = preds_chunked * X_std + X_mean
        
        if X_gt is not None:
            err_full = np.sqrt(np.sum((preds_phys_full - X_gt)**2, axis=1))
            rmse_full = np.sqrt(np.mean(err_full**2))
            
            err_chunked = np.sqrt(np.sum((preds_phys_chunked - X_gt)**2, axis=1))
            rmse_chunked = np.sqrt(np.mean(err_chunked**2))
            
            raw_err = np.sqrt(np.sum((Y_raw - X_gt)**2, axis=1))
            raw_rmse = np.sqrt(np.mean(raw_err**2))
            
            print(f"Full Trajectory RMSE: {rmse_full:.2f} mm")
            print(f"Chunked RMSE (50 steps): {rmse_chunked:.2f} mm")
            print(f"Raw Measurement RMSE: {raw_rmse:.2f} mm")
            print(f"Improvement (Chunked): {(1 - rmse_chunked/raw_rmse)*100:.1f}%")
        
        print(f"Avg Latency: {np.mean(all_latencies):.4f} ms")
        
        # Plotting
        plt.figure(figsize=(12, 8))
        if X_gt is not None:
            plt.plot(X_gt[:, 0], X_gt[:, 1], 'g-', label='Ground Truth', linewidth=2)
        plt.plot(Y_raw[:, 0], Y_raw[:, 1], 'r.', label='Raw Measurements', alpha=0.3, markersize=2)
        plt.plot(preds_phys_full[:, 0], preds_phys_full[:, 1], 'b-', label='KalmanNet Prediction', linewidth=1.5)
        
        plt.title(f"KalmanNet Tracking Results - {f_path.name}")
        plt.xlabel("X (mm)")
        plt.ylabel("Y (mm)")
        plt.legend()
        plt.grid(True)
        
        plot_name = f"eval_{f_path.stem}.png"
        plt.savefig(plot_name)
        plt.close()
        print(f"Plot saved to {plot_name}")

if __name__ == "__main__":
    evaluate_and_plot()
