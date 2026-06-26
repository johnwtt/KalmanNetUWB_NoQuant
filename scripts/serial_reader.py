import serial
import serial.tools.list_ports
import re
import csv
import numpy as np
import sys
import time

# Constants
ANCHORS = np.array([[0, 0], [6000, 0], [6000, 4400], [0, 4400]])
ANCHOR_ID_MAP = {'1912': 1, '4795': 3, '0e0d': 2, 'c91a': 0}
SERIAL_PATTERN = re.compile(r'0x([\da-f]{4}):\s*=(\d+)')
LINE_PATTERN = re.compile(r'^(?:(\d+(?:\.\d+)?)\s*\|\s*)?(.*)$')
BAUD_RATE = 921600

def lse_trilateration(distances):
    if len(distances) < 4 or any(d is None for d in distances):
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

def list_ports():
    ports = [p.device for p in serial.tools.list_ports.comports() 
             if '/dev/ttyUSB' in p.device or '/dev/ttyACM' in p.device]
    return ports

def main():
    ports = list_ports()
    if not ports:
        print("No compatible serial ports found.")
        return

    print("Available ports:")
    for i, p in enumerate(ports):
        print(f"{i}: {p}")
    
    choice = int(input("Select port index: "))
    port = ports[choice]
    
    print(f"Connecting to {port}...")
    ser = serial.Serial(port, BAUD_RATE, timeout=1)
    
    raw_file = open('data_distances.csv', 'w', newline='')
    coord_file = open('data_coords.csv', 'w', newline='')
    
    raw_writer = csv.writer(raw_file)
    raw_writer.writerow(['timestamp', 'd0', 'd1', 'd2', 'd3'])
    
    coord_writer = csv.writer(coord_file)
    coord_writer.writerow(['timestamp', 'x', 'y'])
    
    print("Reading... Press Ctrl+C to stop.")
    try:
        while True:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line: continue
            
            match = LINE_PATTERN.match(line)
            if not match: continue
            
            ts = float(match.group(1)) if match.group(1) else time.time()
            raw_data = match.group(2)
            matches = SERIAL_PATTERN.findall(raw_data)
            
            distances = [None] * 4
            for anchor_id, raw_val in matches:
                if anchor_id in ANCHOR_ID_MAP:
                    distances[ANCHOR_ID_MAP[anchor_id]] = int(raw_val)
            
            # Version 1: Save raw distances
            raw_writer.writerow([ts] + distances)
            
            # Version 2: Save calculated coordinates
            pos = lse_trilateration(distances)
            if not np.isnan(pos).any():
                coord_writer.writerow([ts, pos[0], pos[1]])
                
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        raw_file.close()
        coord_file.close()
        ser.close()

if __name__ == "__main__":
    main()
