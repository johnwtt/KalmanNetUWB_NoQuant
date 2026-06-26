import re
import numpy as np
import argparse
from pathlib import Path
import csv

# Constants from EKF_cali.py
ANCHORS = np.array([
    [0, 0],
    [6000, 0],
    [6000, 4400],
    [0, 4400],
])

ANCHOR_ID_MAP = {
    '1912': 1,
    '4795': 3,
    '0e0d': 2,
    'c91a': 0,
}

CALIBRATION_MODELS = {
    '4795': {'slope': 1, 'offset': 0},
    'c91a': {'slope': 1, 'offset': 0},
    '1912': {'slope': 1, 'offset': 0},
    '0e0d': {'slope': 1, 'offset': 0},
}

SERIAL_PATTERN = re.compile(r'0x([\da-f]{4}):\s*=(\d+)')
# New pattern to handle lines with or without timestamp at the start
LINE_PATTERN = re.compile(r'^(?:(\d+(?:\.\d+)?)\s*\|\s*)?(.*)$')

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
        res = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
        return res
    except Exception:
        return np.array([np.nan, np.nan])

def parse_line(line, last_timestamp):
    match = LINE_PATTERN.match(line)
    if not match:
        return None, None
    
    ts_match = match.group(1)
    raw_data = match.group(2)
    
    # Use timestamp if present, otherwise increment from last
    if ts_match:
        timestamp = float(ts_match)
    else:
        timestamp = last_timestamp + 0.015 # Assume 15ms interval
    
    matches = SERIAL_PATTERN.findall(raw_data)
    distances = [None] * 4
    
    for anchor_id, raw_value in matches:
        if anchor_id in ANCHOR_ID_MAP:
            model = CALIBRATION_MODELS.get(anchor_id, {'slope': 1, 'offset': 0})
            distances[ANCHOR_ID_MAP[anchor_id]] = model['slope'] * int(raw_value) + model['offset']
            
    if any(d is None for d in distances):
        return None, None
        
    pos = lse_trilateration(distances)
    if not np.isnan(pos).any():
        if pos[0] < -2000 or pos[0] > 8000 or pos[1] < -2000 or pos[1] > 8000:
            return timestamp, np.array([np.nan, np.nan])
    return timestamp, pos

def process_file(input_path, output_path, window_size=5):
    print(f"Processing {input_path} -> {output_path} with smoothing (window={window_size})")
    with open(input_path, 'r') as f_in, open(output_path, 'w', newline='') as f_out:
        writer = csv.writer(f_out)
        writer.writerow(['timestamp', 'x', 'y'])
        
        buffer = []
        last_timestamp = 0.0
        for line in f_in:
            ts, pos = parse_line(line, last_timestamp)
            if ts is not None and not np.isnan(pos).any():
                last_timestamp = ts
                buffer.append(pos)
                if len(buffer) > window_size:
                    buffer.pop(0)
                
                smoothed_pos = np.mean(buffer, axis=0)
                writer.writerow([ts, smoothed_pos[0], smoothed_pos[1]])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Path to raw .txt log file")
    parser.add_argument("output", help="Path for output .csv file")
    args = parser.parse_args()
    
    process_file(args.input, args.output)
