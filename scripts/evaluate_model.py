import sys
from pathlib import Path
import pandas as pd
import torch
import numpy as np
import json
import matplotlib.pyplot as plt

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from algos.kalmannet.kalmannet_arch1 import KalmanNetArch1, KNetArch1Args
from algos.kalmannet.custom_dataset_sysmodel import CustomDatasetSysModel
from scripts.model_utils import get_latest_model

def load_test_data(csv_path, stats_path="training_stats.json"):
    df = pd.read_csv(csv_path)
    Y_raw = df[['x', 'y']].values
    
    if 'gt_x' in df.columns and 'gt_y' in df.columns:
        X_gt = df[['gt_x', 'gt_y']].values
    else:
        X_gt = None
        
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    X_mean = np.array(stats['x_mean'])
    X_std = np.array(stats['x_std'])
    
    Y_norm = (Y_raw - X_mean) / X_std
    
    return torch.FloatTensor(Y_norm), X_gt, Y_raw, (X_mean, X_std)

def evaluate_and_plot(csv_path, model_path=None):
    device = torch.device('cpu')
    
    # Load data
    Y_norm, X_gt, Y_raw, (X_mean, X_std) = load_test_data(csv_path)
    
    # Initialize model
    sys_model = CustomDatasetSysModel.build()
    kn = KalmanNetArch1(feature_set=["F1", "F2", "F3", "F4"])
    kn.NNBuild(sys_model, KNetArch1Args(use_cuda=False, n_batch=1, hidden_mult=128, n_gru_layers=2, enable_nan_guards=True, kgain_sigmoid=True))
    if model_path is None:
        model_path = get_latest_model(directory=str(project_root), prefix="trained_kalmannet")
        if model_path is None:
            print("Model weights not found. Exiting.")
            return

    kn.load_state_dict(torch.load(model_path, map_location=device))
    kn.eval()
    
    # Run Inference
    T = Y_norm.shape[0]
    kn.init_hidden(batch_size=1)
    
    # Use first measurement as initial state estimate
    x0_hat = Y_norm[0].unsqueeze(0).unsqueeze(-1) 
    kn.InitSequence(x0_hat, T=T)
    
    preds_norm = []
    with torch.no_grad():
        for t in range(T):
            yt = Y_norm[t].unsqueeze(0).unsqueeze(-1)
            xt_post = kn(yt)
            preds_norm.append(xt_post.squeeze().numpy())
            
    preds_norm = np.array(preds_norm)
    preds_phys = preds_norm * X_std + X_mean
    
    # Calculate Metrics if GT available
    if X_gt is not None:
        rmse = np.sqrt(np.mean(np.sum((preds_phys - X_gt)**2, axis=1)))
        mae = np.mean(np.sqrt(np.sum((preds_phys - X_gt)**2, axis=1)))
        
        raw_rmse = np.sqrt(np.mean(np.sum((Y_raw - X_gt)**2, axis=1)))
        raw_mae = np.mean(np.sqrt(np.sum((Y_raw - X_gt)**2, axis=1)))
        
        print(f"\nResults for {csv_path}:")
        print(f"KalmanNet RMSE: {rmse:.2f} mm | Raw RMSE: {raw_rmse:.2f} mm")
        print(f"KalmanNet MAE:  {mae:.2f} mm | Raw MAE:  {raw_mae:.2f} mm")
    else:
        print(f"\nResults for {csv_path}: (Ground Truth not available)")

    # Plotting
    plt.figure(figsize=(12, 8))
    
    # Raw in Green
    plt.scatter(Y_raw[:, 0], Y_raw[:, 1], s=2, color='green', alpha=0.4, label='Raw Measurements')
    
    # Ground Truth in Red (if exists)
    if X_gt is not None:
        plt.plot(X_gt[:, 0], X_gt[:, 1], 'r--', linewidth=2, label='Ground Truth')
        
    # Prediction in Blue
    plt.plot(preds_phys[:, 0], preds_phys[:, 1], 'b-', linewidth=1.5, label='KalmanNet Prediction')
    
    plt.title(f"KalmanNet Evaluation - {Path(csv_path).name}")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.axis('equal')
    
    out_name = f"eval_{Path(csv_path).stem}.png"
    plt.savefig(out_name)
    print(f"Plot saved to {out_name}")

if __name__ == "__main__":
    test_files = ["test5.csv", "test_new3.csv"]
    for f in test_files:
        if Path(f).exists():
            evaluate_and_plot(f)
        else:
            print(f"File {f} not found.")
