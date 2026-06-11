import pandas as pd
import matplotlib.pyplot as plt
import glob
from pathlib import Path

# Get all CSV files
files = glob.glob('*_output.csv')

# Plot each file individually
for file in files:
    df = pd.read_csv(file)
    test_name = file.replace('_output.csv', '')
    
    plt.figure(figsize=(10, 8))
    plt.title(f"EKF Tracking Results - {test_name}")
    plt.xlabel("X (mm)")
    plt.ylabel("Y (mm)")
    
    plt.plot(df['x'], df['y'], label=test_name, color='r')
    
    plt.grid(True)
    plt.legend()
    
    # Save to root workspace (current directory)
    output_filename = f"{test_name}_plot.png"
    plt.savefig(output_filename)
    plt.close()
    print(f"Plot saved as {output_filename}")
