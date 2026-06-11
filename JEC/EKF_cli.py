import csv
import argparse
import sys
import time
import re
from pathlib import Path
import numpy as np
from filterpy.kalman import ExtendedKalmanFilter

ANCHOR_ID_MAP = {
    '1912': 1,
    '4795': 3,
    '0e0d': 2,
    'c91a': 0,
}

ANCHORS = [
    (0, 0),
    (6000, 0),
    (6000, 4400),
    (0, 4400),
]

TIMESTAMP_PATTERN = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*\|\s*(.*)$')
SERIAL_PATTERN = re.compile(r'0x([\da-f]{4}):\s*=(\d+)')

CALIBRATION_MODELS = {
    '4795': {'slope': 1, 'offset': 0},
    'c91a': {'slope': 1, 'offset': 0},
    '1912': {'slope': 1, 'offset': 0},
    '0e0d': {'slope': 1, 'offset': 0},
}

class EKFPositionTracker:
    def __init__(self):
        self.dim_x = 4
        self.dim_z = 4
        self.ekf = ExtendedKalmanFilter(dim_x=self.dim_x, dim_z=self.dim_z)
        self.ekf.F = np.eye(self.dim_x)
        self.ekf.F[0, 2] = 1.0
        self.ekf.F[1, 3] = 1.0
        self.ekf.P = np.eye(self.dim_x) * 100
        self.ekf.Q = np.eye(self.dim_x) * 0.000001
        self.ekf.R = np.eye(self.dim_z) * 50
        self.ekf.H = np.zeros((self.dim_z, self.dim_x))
        self.initialized = False

    def H_jacobian(self, x):
        H = np.zeros((self.dim_z, self.dim_x))
        for i, anchor in enumerate(ANCHORS):
            dx = x[0] - anchor[0]
            dy = x[1] - anchor[1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist > 0.001:
                H[i, 0] = dx / dist
                H[i, 1] = dy / dist
        return H

    def hx(self, x):
        distances = []
        for anchor in ANCHORS:
            dx = x[0] - anchor[0]
            dy = x[1] - anchor[1]
            distances.append(np.sqrt(dx**2 + dy**2))
        return np.array(distances)

    def initialize(self, initial_pos):
        self.ekf.x = np.array([initial_pos[0], initial_pos[1], 0, 0])
        self.initialized = True

    def update(self, distances, dt=0.1):
        if not self.initialized:
            return None
        self.ekf.F[0, 2] = dt
        self.ekf.F[1, 3] = dt
        self.ekf.predict()
        z = np.array(distances)
        self.ekf.H = self.H_jacobian(self.ekf.x)
        self.ekf.update(z, self.H_jacobian, self.hx)
        return self.ekf.x[:2]

def parse_input_line(line):
    match = TIMESTAMP_PATTERN.match(line)
    if match:
        return float(match.group(1)), match.group(2)
    return None, line

def calibrate_distances(raw_data):
    matches = SERIAL_PATTERN.findall(raw_data)
    distances = [None, None, None, None]
    for anchor_id, raw_value in matches:
        raw_distance = int(raw_value)
        model = CALIBRATION_MODELS.get(anchor_id, {'slope': 1, 'offset': 0})
        calibrated = model['slope'] * raw_distance + model['offset']
        if anchor_id in ANCHOR_ID_MAP:
            distances[ANCHOR_ID_MAP[anchor_id]] = calibrated
    return distances if all(d is not None for d in distances) else []

def lse_trilateration(distances):
    if len(distances) < 4:
        return np.array([np.nan, np.nan])
    x1, y1 = ANCHORS[0]
    d1 = distances[0]
    A, b = [], []
    for i in range(1, 4):
        xi, yi = ANCHORS[i]
        di = distances[i]
        A.append([xi - x1, yi - y1])
        b.append(0.5 * (xi**2 + yi**2 - di**2 - (x1**2 + y1**2 - d1**2)))
    try:
        return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    except Exception:
        return np.array([np.nan, np.nan])

def run_cli_tracker(input_file, output_file):
    tracker = EKFPositionTracker()
    last_sample_time = None
    
    with input_file.open('r', encoding='utf-8', errors='replace') as infile, \
         output_file.open('w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        writer.writerow(['timestamp', 'x', 'y'])
        
        for line in infile:
            if '=' not in line: continue
            sample_time, raw_data = parse_input_line(line)
            if sample_time is None: continue
            
            distances = calibrate_distances(raw_data)
            if not distances: continue
            
            dt = 0.1
            if last_sample_time is not None:
                dt = max(0.001, sample_time - last_sample_time)
            last_sample_time = sample_time
            
            if not tracker.initialized:
                initial_pos = lse_trilateration(distances)
                if not np.isnan(initial_pos).any():
                    tracker.initialize(initial_pos)
                    pos = initial_pos
                else:
                    continue
            else:
                pos = tracker.update(distances, dt)
            
            if pos is not None and not np.isnan(pos).any():
                writer.writerow([sample_time, pos[0], pos[1]])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CLI EKF tracker.")
    parser.add_argument('input', type=Path, help="Input txt file.")
    parser.add_argument('output', type=Path, help="Output csv file.")
    args = parser.parse_args()
    
    run_cli_tracker(args.input, args.output)
