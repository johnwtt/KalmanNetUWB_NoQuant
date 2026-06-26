import sys
import os
from pathlib import Path
import json
import torch

scripts_dir = Path(__file__).parent
project_root = scripts_dir.parent
jec_test_dir = project_root / "JEC" / "data_test"

# Inject paths for imports
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(scripts_dir))

# Configure the dataset split
training_sources = {
    jec_test_dir / "test1.txt": scripts_dir / "test1.csv",
    jec_test_dir / "test2.txt": scripts_dir / "test2.csv",
    jec_test_dir / "test3.txt": scripts_dir / "test3.csv",
    scripts_dir / "test_new1.txt": scripts_dir / "test_new1.csv",
    scripts_dir / "test_new2.txt": scripts_dir / "test_new2.csv",
}

testing_sources = {
    scripts_dir / "test_new3.txt": scripts_dir / "test_new3.csv",
    jec_test_dir / "test4.txt": scripts_dir / "test4.csv",
    jec_test_dir / "test5.txt": scripts_dir / "test5.csv",
}

def step1_preprocess():
    print("--- Step 1: Preprocessing Raw Data (Smoothed 5-point Window) ---")
    from preprocess_data import process_file
    for src, dst in {**training_sources, **testing_sources}.items():
        if not src.exists():
            print(f"Warning: Source {src} not found! Skipping.")
            continue
        process_file(str(src), str(dst))

def step2_add_gt():
    print("\n--- Step 2: Adding Ground Truth ---")
    from add_ground_truth import process_csv
    for dst in {**training_sources, **testing_sources}.values():
        if dst.exists():
            process_csv(str(dst))

def step3_train():
    print("\n--- Step 3: Training KalmanNet ---")
    from run_custom_dataset import load_all_training_data, denormalize
    from algos.kalmannet.kalmannet_arch1 import KalmanNetArch1, KNetArch1Args
    from algos.kalmannet.custom_dataset_sysmodel import CustomDatasetSysModel
    from algos.kalmannet.train_truncated import train_kalmannet_truncated_bptt, TruncBPTTCfg
    from model_utils import save_versioned_model

    training_files = [f for f in training_sources.values() if f.exists()]
    if not training_files:
        print("No training files generated. Aborting.")
        sys.exit(1)
        
    print(f"Training on: {[f.name for f in training_files]}")

    X_train, Y_train, global_stats = load_all_training_data(training_files)
    
    stats_dict = {
        "x_mean": global_stats[0].tolist(),
        "x_std": global_stats[1].tolist()
    }
    with open(project_root / "training_stats.json", "w") as f_stats:
        json.dump(stats_dict, f_stats)
    print("Saved training_stats.json")
    
    sys_model = CustomDatasetSysModel.build()
    kn = KalmanNetArch1(feature_set=["F1", "F2", "F3", "F4"])
    use_gpu = torch.cuda.is_available()
    print(f"Using GPU: {use_gpu}")
    kn.NNBuild(sys_model, KNetArch1Args(use_cuda=use_gpu, n_batch=len(training_files), hidden_mult=128, n_gru_layers=2, enable_nan_guards=True, kgain_sigmoid=True))
    
    X_mean = torch.FloatTensor(global_stats[0]).to(kn.device)
    X_std = torch.FloatTensor(global_stats[1]).to(kn.device)

    train_kalmannet_truncated_bptt(
        kn,
        X_train_long=X_train.numpy(), 
        Y_train_long=Y_train.numpy(),
        batch_size=len(training_files),
        cfg=TruncBPTTCfg(
            epochs=150, 
            lr=1e-5, 
            weight_decay=1e-3,
            grad_clip=0.005, 
            chunk_len=200,
            stride=100,
        ),
        denormalize_fn=lambda x, keep_grad: denormalize(x, X_mean, X_std, keep_grad)
    )
    
    model_path = save_versioned_model(kn.state_dict(), directory=str(project_root), prefix="trained_kalmannet")
    print(f"Model saved to {model_path}")

def step4_evaluate():
    print("\n--- Step 4: Evaluating Model ---")
    from evaluate_model import evaluate_and_plot
    
    # We must reset the current working directory to the project root 
    # so evaluate_and_plot finds training_stats.json where it expects it,
    # or we can pass stats_path directly. evaluate_and_plot looks in current dir.
    os.chdir(str(project_root))
    
    for dst in testing_sources.values():
        if dst.exists():
            evaluate_and_plot(str(dst))

if __name__ == "__main__":
    print(f"Working Directory: {project_root}")
    # Run the sequence
    step1_preprocess()
    step2_add_gt()
    step3_train()
    step4_evaluate()
    print("\nPipeline entirely complete!")
