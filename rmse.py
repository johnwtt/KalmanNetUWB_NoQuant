import numpy as np
from scipy.spatial.distance import cdist
import os
import re
import sys


# ======== Cấu hình đường lý thuyết ========
theoretical_path = np.array([
    [800, 800],
    [5600, 800],
    [5600, 4000],
    [800, 4000],
    [800, 800]
])


def read_xy_from_file(filepath):
    """Đọc dữ liệu dạng X: value Y: value"""

    if not os.path.exists(filepath):
        print(f"[ERROR] File không tồn tại: {filepath}")
        return np.array([])

    data_points = []

    try:
        with open(filepath, "r") as f:
            for line in f:
                match = re.search(
                    r"X:\s*([-\d.]+),\s+Y:\s*([-\d.]+)",
                    line
                )

                if match:
                    x = float(match.group(1))
                    y = float(match.group(2))
                    data_points.append((x, y))

    except Exception as e:
        print(f"[ERROR] Lỗi khi đọc file: {e}")
        return np.array([])

    print(f"Đã đọc {len(data_points)} điểm dữ liệu từ file")
    return np.array(data_points)


# ======== Hàm tính sai số cho mỗi điểm ========
def calculate_errors(data_points, theoretical_path):
    """Tính khoảng cách từ mỗi điểm đến đường lý thuyết"""

    errors = []

    for point in data_points:
        # Khoảng cách đến các điểm trên đường
        dists = cdist([point], theoretical_path)
        min_dist_to_points = np.min(dists)

        # Khoảng cách đến các đoạn thẳng
        min_dist_to_segments = np.inf

        for i in range(len(theoretical_path) - 1):
            p1 = theoretical_path[i]
            p2 = theoretical_path[i + 1]

            seg_len = np.linalg.norm(p2 - p1)

            if seg_len == 0:
                dist = np.linalg.norm(point - p1)
            else:
                # Chiếu điểm lên đoạn thẳng
                t = np.dot(point - p1, p2 - p1) / (seg_len ** 2)
                t = max(0, min(1, t))

                proj = p1 + t * (p2 - p1)
                dist = np.linalg.norm(point - proj)

            if dist < min_dist_to_segments:
                min_dist_to_segments = dist

        errors.append(min(min_dist_to_points, min_dist_to_segments))

    return np.array(errors)


# ======== Hàm tính RMSE ========
def calculate_rmse(errors):
    """Tính Root Mean Square Error"""
    return np.sqrt(np.mean(errors ** 2))


# ======== Main ========
if __name__ == "__main__":

    filepath = "/mnt/user-data/uploads/your_file.txt"

    if len(sys.argv) > 1:
        filepath = sys.argv[1]

    print("=" * 60)
    print("TÍNH TOÁN RMSE")
    print("=" * 60)
    print(f"\nFile dữ liệu: {filepath}")
    print(f"Đường lý thuyết: {len(theoretical_path)} điểm")
    print()

    data_points = read_xy_from_file(filepath)

    if len(data_points) == 0:
        print("\n[ERROR] Không có dữ liệu để xử lý!")
        print("\nĐịnh dạng file cần có:")
        print("X: 1200.5  Y: 2700.3")
        print("X: 1205.2  Y: 2695.1")
        exit(1)

    print("\nĐang tính sai số...")
    errors = calculate_errors(data_points, theoretical_path)

    rmse = calculate_rmse(errors)

    print("\n" + "=" * 60)
    print("KẾT QUẢ")
    print("=" * 60)
    print(f"\nSố điểm dữ liệu  : {len(data_points)}")
    print(f"Sai số trung bình: {np.mean(errors):.3f} mm")
    print(f"Sai số min       : {np.min(errors):.3f} mm")
    print(f"Sai số max       : {np.max(errors):.3f} mm")
    print(f"Độ lệch chuẩn    : {np.std(errors):.3f} mm")
    print(f"\n>>> RMSE         : {rmse:.3f} mm <<<")
    print("\n" + "=" * 60)

    print("\nPhân phối sai số:")

    percentiles = [50, 75, 90, 95, 99]

    for p in percentiles:
        val = np.percentile(errors, p)
        print(f"  {p}% điểm có sai số ≤ {val:.3f} mm")
