import os
import re
import numpy as np
import argparse
from collections import defaultdict

# =========================
# Parse Q:
# 0001 -> 0.0001
# 001  -> 0.001
# 01   -> 0.01
# =========================
def parse_q(q_str):
    if q_str.startswith("0") and len(q_str) > 1:
        return float("0." + q_str)
    return float(q_str)


XY_PATTERN = re.compile(
    r"X:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,?\s*"
    r"Y:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))"
)


# =========================
# Đọc dữ liệu X Y
# =========================
def read_xy(filepath):
    points = []

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:

            match = XY_PATTERN.search(line)

            if match:
                x = float(match.group(1))
                y = float(match.group(2))
                points.append([x, y])

    return np.array(points)


# =========================
# Đường lý thuyết
# =========================
theoretical_path = np.array([
    [800, 800],
    [5600, 800],
    [5600, 4000],
    [800, 4000],
    [800, 800]
])


# =========================
# Khoảng cách điểm -> đoạn thẳng
# =========================
def point_to_segment_distance(point, p1, p2):

    seg = p2 - p1
    seg_len2 = np.dot(seg, seg)

    if seg_len2 == 0:
        return np.linalg.norm(point - p1)

    t = np.dot(point - p1, seg) / seg_len2
    t = np.clip(t, 0, 1)

    proj = p1 + t * seg

    return np.linalg.norm(point - proj)


# =========================
# Tính RMSE
# =========================
def calculate_rmse(points):

    errors = []

    for pt in points:

        min_dist = np.inf

        for i in range(len(theoretical_path) - 1):

            p1 = theoretical_path[i]
            p2 = theoretical_path[i + 1]

            d = point_to_segment_distance(pt, p1, p2)

            if d < min_dist:
                min_dist = d

        errors.append(min_dist)

    errors = np.array(errors)

    rmse = np.sqrt(np.mean(errors ** 2))

    return rmse


# =========================
# Parse filename
#
# EKF_Q_0001_R_1_2.txt
#
# -> Q = 0.0001
# -> R = 1
# -> run = 2
# =========================
def parse_filename(filename):
    pattern = r'([A-Z]+)_Q_?([0-9]+)_R_?([0-9]+)_([0-9]+)\.txt'

    match = re.match(pattern, filename)

    if not match:
        return None

    algo = match.group(1)

    q_raw = match.group(2)
    r_raw = match.group(3)
    run_raw = match.group(4)

    q = parse_q(q_raw)
    r = parse_q(r_raw)
    run = int(run_raw)

    return algo, q, r, run

# =========================
# MAIN
# =========================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("directory")

    args = parser.parse_args()

    results = defaultdict(list)

    # key:
    # (algo, q, r)
    #
    # value:
    # [rmse1, rmse2, rmse3]

    for filename in os.listdir(args.directory):

        if not filename.endswith(".txt"):
            continue

        parsed = parse_filename(filename)

        if parsed is None:
            print(f"[SKIP] {filename}")
            continue

        algo, q, r, run = parsed

        filepath = os.path.join(args.directory, filename)

        points = read_xy(filepath)

        if len(points) == 0:
            print(f"[EMPTY] {filename}")
            continue

        rmse = calculate_rmse(points)

        results[(algo, q, r)].append(rmse)

        print(
            f"{filename:35s} | "
            f"Q={q:<10g} | "
            f"R={r:<5g} | "
            f"Run={run} | "
            f"RMSE={rmse:.2f} mm"
        )

    print("\n" + "=" * 70)
    print("AVERAGE RMSE")
    print("=" * 70)

    sorted_keys = sorted(results.keys(), key=lambda x: (x[0], x[2], x[1]))

    for algo, q, r in sorted_keys:

        values = np.array(results[(algo, q, r)])

        mean_rmse = np.mean(values)

        std_rmse = np.std(values)

        min_rmse = np.min(values)
        max_rmse = np.max(values)

        print(
            f"{algo} | "
            f"Q={q:<10g} | "
            f"R={r:<5g} | "
            f"Mean={mean_rmse:8.2f} mm | "
            f"Std=±{std_rmse:7.2f} | "
            f"Range=[{min_rmse:.2f}, {max_rmse:.2f}]"
        )


if __name__ == "__main__":
    main()
