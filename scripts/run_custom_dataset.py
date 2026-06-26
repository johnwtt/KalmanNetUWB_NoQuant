import sys
from pathlib import Path
import pandas as pd
import torch
import numpy as np
import json

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from algos.kalmannet.kalmannet_arch1 import KalmanNetArch1, KNetArch1Args
from algos.kalmannet.train_truncated import train_kalmannet_truncated_bptt, TruncBPTTCfg
from algos.kalmannet.custom_dataset_sysmodel import CustomDatasetSysModel
from scripts.model_utils import save_versioned_model

def load_all_training_data(training_files):
    all_X = []
    all_Y = []
    
    # First pass: find global stats and min length for truncation
    all_df = []
    for f in training_files:
        df = pd.read_csv(f)
        all_df.append(df)
        
    combined_df = pd.concat(all_df)
    
    # For stats, we only use 'x' and 'y' (measurements) as they are the input to normalization
    Y_combined = combined_df[['x', 'y']].values
    X_mean = Y_combined.mean(axis=0)
    X_std = Y_combined.std(axis=0) + 1e-6
    
    # Truncate all trajectories to the length of the shortest one for batching
    min_len = min(len(df) for df in all_df)
    print(f"Truncating all trajectories to min_len: {min_len}")
    
    for df in all_df:
        Y = df[['x', 'y']].values[:min_len]
        if 'gt_x' in df.columns and 'gt_y' in df.columns:
            X = df[['gt_x', 'gt_y']].values[:min_len]
        else:
            X = Y.copy()
            
        # Normalize
        Y_norm = (Y - X_mean) / X_std
        X_norm = (X - X_mean) / X_std
        
        all_Y.append(Y_norm)
        all_X.append(X_norm)
        
    # Stack into [N, T, dim]
    Y_stacked = np.stack(all_Y)
    X_stacked = np.stack(all_X)
    
    return torch.FloatTensor(X_stacked), torch.FloatTensor(Y_stacked), (X_mean, X_std)

def denormalize(data, mean, std, keep_grad=False):
    if keep_grad:
        return data * std + mean
    return data.detach() * std + mean

def main():
    all_test_files = sorted(list(Path(".").glob("test*.csv")))
    exclude = ["test_new3.csv", "test5.csv"]
    training_files = [f for f in all_test_files if f.name not in exclude and "_output" not in f.name and "_scrambled" not in f.name]
    
    print(f"Training on: {[f.name for f in training_files]}")
    
    X_train, Y_train, global_stats = load_all_training_data(training_files)
    
    stats_dict = {
        "x_mean": global_stats[0].tolist(),
        "x_std": global_stats[1].tolist()
    }
    with open("training_stats.json", "w") as f_stats:
        json.dump(stats_dict, f_stats)
    print("Global training stats saved to training_stats.json")

    # Initialize model with slightly more capacity
    sys_model = CustomDatasetSysModel.build()
    kn = KalmanNetArch1(feature_set=["F1", "F2", "F3", "F4"]) # Use all features
    kn.NNBuild(sys_model, KNetArch1Args(use_cuda=False, n_batch=len(training_files), hidden_mult=128, n_gru_layers=2, enable_nan_guards=True, kgain_sigmoid=True))
    
    X_mean = torch.FloatTensor(global_stats[0]).to(kn.device)
    X_std = torch.FloatTensor(global_stats[1]).to(kn.device)

    # Combined training
    train_kalmannet_truncated_bptt(
        kn,
        X_train_long=X_train.numpy(), 
        Y_train_long=Y_train.numpy(),
        batch_size=len(training_files),
        cfg=TruncBPTTCfg(
            epochs=250, 
            lr=5e-4, 
            weight_decay=1e-4, # Reduced to fit better
            grad_clip=0.1, 
            chunk_len=500,
            stride=100,
        ),
        denormalize_fn=lambda x, keep_grad: denormalize(x, X_mean, X_std, keep_grad)
    )
    
    # Save the trained model
    model_path = save_versioned_model(kn.state_dict(), directory=".", prefix="trained_kalmannet")
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()
