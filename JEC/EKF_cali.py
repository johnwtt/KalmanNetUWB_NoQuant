import csv
import argparse
import sys
import time
import threading
import re
from pathlib import Path
import numpy as np
from queue import Queue
from filterpy.kalman import ExtendedKalmanFilter
from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg

# ... (ANCHOR_ID_MAP, ANCHORS, DEFAULT_INPUT_FILE, etc. remain the same)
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

DEFAULT_INPUT_FILE = Path(__file__).with_name('EKF.txt')
READ_DELAY = 0.015
TIMESTAMP_PATTERN = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*\|\s*(.*)$')

CALIBRATION_MODELS = {
    '4795': {'slope': 1, 'offset': 0},
    'c91a': {'slope': 1, 'offset': 0},
    '1912': {'slope': 1, 'offset': 0},
    '0e0d': {'slope': 1, 'offset': 0},
}


def collect_input_files(input_paths):
    if not input_paths:
        input_paths = [DEFAULT_INPUT_FILE]

    input_files = []
    for input_path in input_paths:
        path = Path(input_path).expanduser()

        if path.is_file() and path.suffix.lower() == '.txt':
            input_files.append(path)
        elif path.is_dir():
            input_files.extend(sorted(file for file in path.rglob('*')
                                      if file.is_file() and file.suffix.lower() == '.txt'))
        elif path.is_file():
            print(f"Skip non-txt file: {path}")
        else:
            print(f"Input path not found: {path}")

    return input_files


def parse_input_line(line):
    match = TIMESTAMP_PATTERN.match(line)
    if match:
        return float(match.group(1)), match.group(2)
    return None, line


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
        self.dt = 0.1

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
            return np.array([np.nan, np.nan])

        self.dt = dt
        self.ekf.F[0, 2] = dt
        self.ekf.F[1, 3] = dt

        self.ekf.predict()
        z = np.array(distances)
        self.ekf.H = self.H_jacobian(self.ekf.x)
        self.ekf.update(z, self.H_jacobian, self.hx)

        return self.ekf.x[:2]


class Tracker(QtWidgets.QMainWindow):
    def __init__(self, input_files):
        super().__init__()
        self.setWindowTitle("UWB Tracking - EKF")
        self.setGeometry(100, 100, 900, 700)
        self.data_queue = Queue()
        self.serial_pattern = re.compile(r'0x([\da-f]{4}):\s*=(\d+)')
        self.ekf_tracker = EKFPositionTracker()
        self.ekf_initialized = False
        self.last_update_time = time.time()
        self.last_sample_time = None
        self.input_done = False
        self.input_files = input_files
        self.trail_history = []
        self.fps_time = time.time()

        # CSV output setup
        self.output_csv = Path('ekf_results.csv')
        self.csv_file = self.output_csv.open('w', newline='', encoding='utf-8')
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow(['timestamp', 'x', 'y'])

        self.init_ui()
        self.start_file_thread()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(15)

    def init_ui(self):
        # ... (same as before)
        main_widget = QtWidgets.QWidget()
        self.setCentralWidget(main_widget)
        layout = QtWidgets.QVBoxLayout(main_widget)

        self.plot_widget = pg.PlotWidget()
        layout.addWidget(self.plot_widget)

        info_panel = QtWidgets.QHBoxLayout()
        self.position_label = QtWidgets.QLabel("X: -, Y: -")
        self.position_label.setStyleSheet("font-size: 11px; padding: 5px; color: white; background-color: #2b2b2b;")
        info_panel.addWidget(self.position_label)

        self.distance_label = QtWidgets.QLabel("Distances: - - - -")
        self.distance_label.setStyleSheet("font-size: 11px; padding: 5px; color: white; background-color: #2b2b2b;")
        info_panel.addWidget(self.distance_label)

        self.file_label = QtWidgets.QLabel(f"Files: {len(self.input_files)}")
        self.file_label.setStyleSheet("font-size: 11px; padding: 5px; color: white; background-color: #2b2b2b;")
        info_panel.addWidget(self.file_label)
        layout.addLayout(info_panel)

        self.plot_widget.setXRange(-1000, 7000)
        self.plot_widget.setYRange(-1000, 5400)
        self.plot_widget.setTitle("UWB Tracking - EKF from TXT")
        self.plot_widget.setLabel('left', 'Y (mm)')
        self.plot_widget.setLabel('bottom', 'X (mm)')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)

        for i, (x, y) in enumerate(ANCHORS):
            self.plot_widget.plot([x], [y], pen=None, symbol='s',
                                  symbolSize=15, symbolBrush='b')
            anchor_label = pg.TextItem(text=f"A{i}", color='b', anchor=(0.5, 1.5))
            anchor_label.setPos(x, y)
            self.plot_widget.addItem(anchor_label)

        self.fpt_scatter = self.plot_widget.plot([], [], pen=None, symbol='o',
                                                 symbolSize=18, symbolBrush='r')
        self.trail_curve = self.plot_widget.plot([], [], pen=pg.mkPen('r', width=2))

        self.fpt_text = pg.TextItem(text="TAG", color='r', anchor=(0.5, -1.5))
        self.plot_widget.addItem(self.fpt_text)

        room_x = [ANCHORS[0][0], ANCHORS[1][0], ANCHORS[2][0], ANCHORS[3][0], ANCHORS[0][0]]
        room_y = [ANCHORS[0][1], ANCHORS[1][1], ANCHORS[2][1], ANCHORS[3][1], ANCHORS[0][1]]
        self.plot_widget.plot(room_x, room_y, pen=pg.mkPen('g', width=2))

    def start_file_thread(self):
        threading.Thread(target=self.file_reader, daemon=True).start()

    def file_reader(self):
        try:
            for input_file in self.input_files:
                with input_file.open('r', encoding='utf-8', errors='replace') as file:
                    for line in file:
                        if line and '=' in line:
                            self.data_queue.put(parse_input_line(line))
                            time.sleep(READ_DELAY)
        except Exception as e:
            print("File read error:", e)
        finally:
            self.input_done = True
            # Close CSV when done
            self.csv_file.close()

    def get_sample_dt(self, sample_time):
        if sample_time is None:
            return READ_DELAY

        if self.last_sample_time is None:
            self.last_sample_time = sample_time
            return READ_DELAY

        dt = sample_time - self.last_sample_time
        self.last_sample_time = sample_time

        if dt <= 0:
            return READ_DELAY
        return dt

    def calibrate_distances(self, raw_data):
        matches = self.serial_pattern.findall(raw_data)
        distances = [None, None, None, None]

        for anchor_id, raw_value in matches:
            raw_distance = int(raw_value)
            model = CALIBRATION_MODELS.get(anchor_id, {'slope': 1, 'offset': 0})
            calibrated = model['slope'] * raw_distance + model['offset']
            if anchor_id in ANCHOR_ID_MAP:
                distances[ANCHOR_ID_MAP[anchor_id]] = calibrated

        if any(d is None for d in distances):
            return []
        return distances

    def lse_trilateration(self, distances):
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
        except Exception as e:
            print("LSE error:", e)
            return np.array([np.nan, np.nan])

    def process_pending_data(self):
        latest_pos = None
        latest_distances = None

        while not self.data_queue.empty():
            sample_time, raw_data = self.data_queue.get()
            distances = self.calibrate_distances(raw_data)

            if len(distances) >= 4:
                dt = self.get_sample_dt(sample_time)
                initial_pos = self.lse_trilateration(distances[:4])

                if not np.isnan(initial_pos).any():
                    if not self.ekf_initialized:
                        self.ekf_tracker.initialize(initial_pos)
                        self.ekf_initialized = True
                        pos = initial_pos
                    else:
                        pos = self.ekf_tracker.update(distances[:4], dt)

                    if not np.isnan(pos).any():
                        print(f"X: {pos[0]:.2f}, Y: {pos[1]:.2f}")
                        # Write to CSV
                        self.csv_writer.writerow([sample_time, pos[0], pos[1]])
                        latest_pos = pos
                        latest_distances = distances[:4]

        return latest_pos, latest_distances

    def update_plot(self):
        current_time = time.time()
        fps = 1.0 / max(current_time - self.fps_time, 0.001)
        self.fps_time = current_time

        pos, distances = self.process_pending_data()

        if pos is not None:
            self.trail_history.append(pos)
            if len(self.trail_history) > 1500:
                self.trail_history = self.trail_history[-1500:]

            self.fpt_scatter.setData([pos[0]], [pos[1]])
            self.fpt_text.setPos(pos[0], pos[1])
            self.position_label.setText(f"X: {pos[0]:.2f}, Y: {pos[1]:.2f}")

            if distances is not None:
                dist_text = " | ".join(f"A{i}: {d:.0f}mm" for i, d in enumerate(distances))
                self.distance_label.setText(dist_text)

            trail = np.array(self.trail_history)
            self.trail_curve.setData(trail[:, 0], trail[:, 1])

        if self.input_done and self.data_queue.empty():
            self.timer.stop()
            self.setWindowTitle(f"UWB Tracking - EKF (Done, {len(self.trail_history)} points)")
        else:
            self.setWindowTitle(f"UWB Tracking - EKF (FPS: {fps:.1f})")

    def run(self):
        self.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EKF tracker from txt data files.")
    parser.add_argument(
        'inputs',
        nargs='*',
        help="Txt file(s) or folder(s). If empty, EKF.txt next to this script is used.",
    )
    args = parser.parse_args()

    input_files = collect_input_files(args.inputs)
    if not input_files:
        raise SystemExit("No txt input files found.")

    app = QtWidgets.QApplication(sys.argv)
    tracker = Tracker(input_files)
    tracker.run()
    sys.exit(app.exec_())
