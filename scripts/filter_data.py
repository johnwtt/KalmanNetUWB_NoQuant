import pandas as pd
import numpy as np
from pathlib import Path

def filter_outliers(csv_path, max_jump=1000):
    """
    Remove points where the jump from previous position exceeds max_jump (mm).
    """
    df = pd.read_csv(csv_path)
    if len(df) < 2:
        return
    
    # Calculate jump distance between consecutive points
    coords = df[['x', 'y']].values
    diffs = np.diff(coords, axis=0)
    dists = np.sqrt(np.sum(diffs**2, axis=1))
    
    # Identify indices of valid points (keeping first point)
    valid_mask = np.concatenate(([True], dists < max_jump))
    
    df_filtered = df[valid_mask]
    df_filtered.to_csv(csv_path, index=False)
    print(f"Filtered {csv_path}: removed {len(df) - len(df_filtered)} points")

if __name__ == "__main__":
    for f in Path(".").glob("test*.csv"):
        filter_outliers(f)
