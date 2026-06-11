import pandas as pd
import matplotlib.pyplot as plt
import glob
from pathlib import Path

# Get all CSV files produced by EKF tracker
ekf_files = glob.glob('*_output.csv')

# Plot each file individually with ground truth from corresponding .csv file
for file in ekf_files:
    test_name = file.replace('_output.csv', '')
    
    # Load EKF results
    df_ekf = pd.read_csv(file)
    
    # Load corresponding ground truth file
    gt_file = f"{test_name}.csv"
    if not Path(gt_file).exists():
        print(f"Ground truth file {gt_file} not found, skipping...")
        continue
        
    df_gt = pd.read_csv(gt_file)
    
    plt.figure(figsize=(10, 8))
    plt.title(f"EKF vs Ground Truth - {test_name}")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    
    # Plot EKF
    plt.plot(df_ekf['x'], df_ekf['y'], label='EKF Tracker', color='r', alpha=0.7)
    
    # Plot GT
    plt.plot(df_gt['gt_x'], df_gt['gt_y'], label='Ground Truth', color='g', linestyle='--')
    
    plt.grid(True)
    plt.legend()
    
    # Save
    output_filename = f"{test_name}_vs_gt_plot.png"
    plt.savefig(output_filename)
    plt.close()
    print(f"Plot saved as {output_filename}")
