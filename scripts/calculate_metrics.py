import numpy as np
import pandas as pd
from pathlib import Path

# Ground truth rectangular path (from MEAN.py/rmse.py)
THEORETICAL_PATH = np.array([
    [800, 800],
    [5600, 800],
    [5600, 4000],
    [800, 4000],
    [800, 800]
])

def point_to_segment_distance(point, p1, p2):
    seg = p2 - p1
    seg_len2 = np.dot(seg, seg)
    if seg_len2 == 0:
        return np.linalg.norm(point - p1)
    t = np.dot(point - p1, seg) / seg_len2
    t = np.clip(t, 0, 1)
    proj = p1 + t * seg
    return np.linalg.norm(point - proj)

def calculate_min_dist_to_path(point):
    corners = np.array([
        [800, 800],
        [5600, 800],
        [5600, 4000],
        [800, 4000]
    ])
    
    # Check if point is close to any corner
    for corner in corners:
        if np.linalg.norm(point - corner) < 50:
            return 0
    
    min_dist = np.inf
    for i in range(len(THEORETICAL_PATH) - 1):
        dist = point_to_segment_distance(point, THEORETICAL_PATH[i], THEORETICAL_PATH[i+1])
        if dist < min_dist:
            min_dist = dist
    return min_dist

def process_csv(csv_path):
    df = pd.read_csv(csv_path)
    points = df[['x', 'y']].values
    
    distances = [calculate_min_dist_to_path(pt) for pt in points]
    rmse = np.sqrt(np.mean(np.array(distances)**2))
    return rmse

if __name__ == "__main__":
    csv_files = sorted(Path(".").glob("test*.csv"))
    print(f"{'File':<15} | {'RMSE (mm)':<10}")
    print("-" * 30)
    for f in csv_files:
        rmse = process_csv(f)
        print(f"{f.name:<15} | {rmse:.2f}")
