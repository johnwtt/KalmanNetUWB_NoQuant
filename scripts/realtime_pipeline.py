import serial
import serial.tools.list_ports
import re
import numpy as np
import time
import sys
import threading
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch
import json

# Add project root to sys.path so we can import algos
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from algos.kalmannet.kalmannet_arch1 import KalmanNetArch1, KNetArch1Args
from algos.kalmannet.custom_dataset_sysmodel import CustomDatasetSysModel
from scripts.model_utils import get_latest_model

# --- Constants & Global Variables ---
ANCHORS = np.array([[0, 0], [6000, 0], [6000, 4400], [0, 4400]])
ANCHOR_ID_MAP = {'1912': 1, '4795': 3, '0e0d': 2, 'c91a': 0}
SERIAL_PATTERN = re.compile(r'0x([\da-f]{4}):\s*=(\d+)')
LINE_PATTERN = re.compile(r'^(?:(\d+(?:\.\d+)?)\s*\|\s*)?(.*)$')
BAUD_RATE = 921600

THEORETICAL_PATH = np.array([
    [800, 800],
    [5600, 800],
    [5600, 4000],
    [800, 4000],
    [800, 800]
])

# Shared data structures for the plot
data_lock = threading.Lock()
plot_raw_x, plot_raw_y = [], []
plot_smooth_x, plot_smooth_y = [], []
plot_gt_x, plot_gt_y = [], []
plot_kalman_x, plot_kalman_y = [], []

is_running = True

# --- Helper Functions ---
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

def get_projection_on_segment(point, p1, p2):
    seg = p2 - p1
    seg_len2 = np.dot(seg, seg)
    if seg_len2 == 0:
        return p1
    t = np.dot(point - p1, seg) / seg_len2
    t = np.clip(t, 0, 1)
    return p1 + t * seg

def find_ground_truth(point):
    corners = np.array([[800, 800], [5600, 800], [5600, 4000], [800, 4000]])
    for corner in corners:
        if np.linalg.norm(point - corner) < 50:
            return corner
    
    best_proj = None
    min_dist = np.inf
    for i in range(len(THEORETICAL_PATH) - 1):
        proj = get_projection_on_segment(point, THEORETICAL_PATH[i], THEORETICAL_PATH[i+1])
        dist = np.linalg.norm(point - proj)
        if dist < min_dist:
            min_dist = dist
            best_proj = proj
    return best_proj

def list_ports():
    return [p.device for p in serial.tools.list_ports.comports() 
            if '/dev/ttyUSB' in p.device or '/dev/ttyACM' in p.device]

# --- Neural Network Setup ---
def setup_kalmannet():
    print("Loading KalmanNet...")
    sys_model = CustomDatasetSysModel.build()
    
    # We use feature set F1-F4 based on run_custom_dataset.py
    kn = KalmanNetArch1(feature_set=["F1", "F2", "F3", "F4"])
    # Adjust args based on what was likely used for training
    kn.NNBuild(sys_model, KNetArch1Args(use_cuda=False, n_batch=1, hidden_mult=128, n_gru_layers=2, enable_nan_guards=True, kgain_sigmoid=True))
    
    model_path = get_latest_model(directory=str(project_root), prefix="trained_kalmannet")
    if model_path is None or not Path(model_path).exists():
        print("Model weights not found. Exiting.")
        sys.exit(1)
            
    kn.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    kn.eval()
    
    stats_path = project_root / "training_stats.json"
    if not stats_path.exists():
        print(f"Error: {stats_path} not found. Exiting.")
        sys.exit(1)
        
    with open(stats_path, "r") as f_stats:
        stats_dict = json.load(f_stats)
    mean = torch.FloatTensor(stats_dict["x_mean"])
    std = torch.FloatTensor(stats_dict["x_std"])
    
    print("KalmanNet loaded successfully.")
    return kn, mean, std

# --- Serial Thread ---
def serial_thread_loop(port, kn, mean, std):
    global is_running
    
    print(f"Connecting to {port}...")
    try:
        ser = serial.Serial(port, BAUD_RATE, timeout=1)
    except Exception as e:
        print(f"Failed to connect to {port}: {e}")
        is_running = False
        return
        
    window_size = 5
    buffer = []
    
    # Initialize KalmanNet state
    kn.init_hidden(batch_size=1)
    initialized_kn = False

    print("Listening to serial port...")
    while is_running:
        try:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
        except serial.SerialException:
            break
            
        if not line: continue
        
        match = LINE_PATTERN.match(line)
        if not match: continue
        
        raw_data = match.group(2)
        matches = SERIAL_PATTERN.findall(raw_data)
        
        distances = [None] * 4
        for anchor_id, raw_val in matches:
            if anchor_id in ANCHOR_ID_MAP:
                distances[ANCHOR_ID_MAP[anchor_id]] = int(raw_val)
        
        pos = lse_trilateration(distances)
        if np.isnan(pos).any():
            continue
            
        # 1. Raw LSE
        raw_x, raw_y = pos[0], pos[1]
        
        # 2. Moving Average
        buffer.append(pos)
        if len(buffer) > window_size:
            buffer.pop(0)
            
        smoothed_pos = np.mean(buffer, axis=0)
        smooth_x, smooth_y = smoothed_pos[0], smoothed_pos[1]
        
        # 3. Ground Truth Projection
        gt_pos = find_ground_truth(smoothed_pos)
        gt_x, gt_y = gt_pos[0], gt_pos[1]
        
        # 4. KalmanNet Inference
        y_tensor = torch.FloatTensor(smoothed_pos)
        y_norm = (y_tensor - mean) / std
        y_norm = y_norm.unsqueeze(0).unsqueeze(-1) # [1, 2, 1]
        
        with torch.no_grad():
            if not initialized_kn:
                kn.InitSequence(y_norm, T=1) # T doesn't matter much for step-by-step
                initialized_kn = True
                pred = y_tensor # First step, prediction is just the input
            else:
                pred_norm = kn(y_norm).squeeze(-1).squeeze(0) # [2]
                pred = pred_norm * std + mean # Denormalize
        
        kn_x, kn_y = pred[0].item(), pred[1].item()
        
        # Safely append to shared lists
        with data_lock:
            plot_raw_x.append(raw_x)
            plot_raw_y.append(raw_y)
            plot_smooth_x.append(smooth_x)
            plot_smooth_y.append(smooth_y)
            plot_gt_x.append(gt_x)
            plot_gt_y.append(gt_y)
            plot_kalman_x.append(kn_x)
            plot_kalman_y.append(kn_y)
            
    ser.close()
    print("Serial thread stopped.")

# --- Matplotlib Animation ---
def animate(i, ax, scat_raw, scat_smooth, scat_gt, scat_kn):
    with data_lock:
        if not plot_raw_x:
            return scat_raw, scat_smooth, scat_gt, scat_kn
            
        # Optional: Only show the last N points to keep the plot clean
        N = 500
        
        scat_raw.set_offsets(np.c_[plot_raw_x[-N:], plot_raw_y[-N:]])
        scat_smooth.set_offsets(np.c_[plot_smooth_x[-N:], plot_smooth_y[-N:]])
        scat_gt.set_offsets(np.c_[plot_gt_x[-N:], plot_gt_y[-N:]])
        scat_kn.set_offsets(np.c_[plot_kalman_x[-N:], plot_kalman_y[-N:]])
        
    return scat_raw, scat_smooth, scat_gt, scat_kn

def main():
    global is_running
    
    ports = list_ports()
    if not ports:
        print("No compatible serial ports found. Using /dev/ttyUSB0 as fallback for demo.")
        ports = ['/dev/ttyUSB0']
        
    print("Available ports:")
    for i, p in enumerate(ports):
        print(f"{i}: {p}")
        
    try:
        choice = int(input("Select port index: "))
        port = ports[choice]
    except (ValueError, IndexError):
        print("Invalid choice. Exiting.")
        return

    kn, mean, std = setup_kalmannet()

    # Start serial thread
    thread = threading.Thread(target=serial_thread_loop, args=(port, kn, mean, std))
    thread.daemon = True
    thread.start()
    
    # Setup plot
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title("Real-Time UWB Trajectory")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.grid(True)
    
    # Plot anchors
    ax.scatter(ANCHORS[:, 0], ANCHORS[:, 1], c='black', marker='s', s=100, label='Anchors')
    
    # Plot theoretical path
    ax.plot(THEORETICAL_PATH[:, 0], THEORETICAL_PATH[:, 1], 'k--', alpha=0.5, label='Theoretical Path')
    
    # Initialize scatters
    scat_raw = ax.scatter([], [], c='gray', s=10, alpha=0.3, label='Raw LSE')
    scat_smooth = ax.scatter([], [], c='blue', s=20, alpha=0.6, label='Smoothed LSE')
    scat_gt = ax.scatter([], [], c='green', s=30, alpha=0.8, marker='x', label='Ground Truth')
    scat_kn = ax.scatter([], [], c='red', s=30, alpha=0.9, marker='*', label='KalmanNet')
    
    # Pre-set limits based on anchors
    ax.set_xlim(-1000, 7000)
    ax.set_ylim(-1000, 5400)
    
    ax.legend(loc='upper right')
    
    ani = animation.FuncAnimation(fig, animate, fargs=(ax, scat_raw, scat_smooth, scat_gt, scat_kn), 
                                  interval=100, blit=True)
    
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        is_running = False
        thread.join(timeout=1.0)
        print("Done.")

if __name__ == "__main__":
    main()
