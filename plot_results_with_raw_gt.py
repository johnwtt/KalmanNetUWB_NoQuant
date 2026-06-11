import pandas as pd
import matplotlib.pyplot as plt
import glob
from pathlib import Path
import numpy as np

# Re-import ground truth logic
from scripts.add_ground_truth import find_ground_truth

# Get all CSV files produced by EKF tracker
ekf_files = glob.glob('*_output.csv')

# Plot each file individually
for file in ekf_files:
    test_name = file.replace('_output.csv', '')
    
    # Load EKF results
    df_ekf = pd.read_csv(file)
    
    # Generate GT based on EKF points (using project logic)
    points = df_ekf[['x', 'y']].values
    gt_coords = np.array([find_ground_truth(pt) for pt in points])
    
    plt.figure(figsize=(10, 8))
    plt.title(f"EKF vs Generated Ground Truth - {test_name}")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    
    # Plot EKF
    plt.plot(df_ekf['x'], df_ekf['y'], label='EKF Tracker', color='r', alpha=0.7)
    
    # Plot GT
    plt.plot(gt_coords[:, 0], gt_coords[:, 1], label='Ground Truth', color='g', linestyle='--')
    
    plt.grid(True)
    plt.legend()
    
    # Save
    output_filename = f"{test_name}_vs_raw_gt_plot.png"
    plt.savefig(output_filename)
    plt.close()
    print(f"Plot saved as {output_filename}")
