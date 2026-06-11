import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# Get all CSV files
files = glob.glob('*_output.csv')
files.sort()

# Setup plot
plt.figure(figsize=(10, 8))
plt.title("EKF Tracking Results")
plt.xlabel("X (mm)")
plt.ylabel("Y (mm)")

# Plot each file
for file in files:
    df = pd.read_csv(file)
    plt.plot(df['x'], df['y'], label=file.replace('_output.csv', ''))

plt.legend()
plt.grid(True)
plt.savefig('ekf_results_plot.png')
print("Plot saved as ekf_results_plot.png")
