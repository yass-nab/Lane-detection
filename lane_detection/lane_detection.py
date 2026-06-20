import cv2
import numpy as np
from collections import deque

# ── Smoothing buffer (remembers last 10 frames) ────────────────────────
left_history  = deque(maxlen=10)
right_history = deque(maxlen=10)

def process_frame(frame):
    global left_history, right_history

    height, width = frame.shape[:2]

    # ── Preprocessing ──────────────────────────────────────────────────
    gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur   = cv2.GaussianBlur(gray, (5, 5), 0)
    edges  = cv2.Canny(blur, 50, 150)

    # ── ROI mask ───────────────────────────────────────────────────────
    polygon = np.array([[
        (0,              height),
        (width,          height),
        (width//2 + 120, height//2),
        (width//2 - 120, height//2),
    ]], dtype=np.int32)
    mask   = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    masked = cv2.bitwise_and(edges, mask)

    # ── Hough lines ────────────────────────────────────────────────────
    lines = cv2.HoughLinesP(masked, 1, np.pi/180,
                            threshold=40,
                            minLineLength=20,
                            maxLineGap=200)

    left_pts, right_pts = [], []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            if slope < -0.3:
                left_pts.append((slope, intercept))
            elif slope > 0.3:
                right_pts.append((slope, intercept))

    # ── Smooth lines using history ─────────────────────────────────────
    if left_pts:
        left_history.append(np.mean(left_pts, axis=0))
    if right_pts:
        right_history.append(np.mean(right_pts, axis=0))

    y1_line = height
    y2_line = int(height * 0.55)

    def make_line(history):
        if not history:
            return None
        slope, intercept = np.mean(history, axis=0)
        x1 = int((y1_line - intercept) / slope)
        x2 = int((y2_line - intercept) / slope)
        return (x1, y1_line, x2, y2_line)

    left_line  = make_line(left_history)
    right_line = make_line(right_history)

    # ── Lane departure warning ─────────────────────────────────────────
    lane_center    = width // 2
    car_center     = width // 2  # assumed center of camera
    departure      = False
    departure_side = ""

    if left_line and right_line:
        lane_center = (left_line[0] + right_line[0]) // 2
        offset      = car_center - lane_center

        if abs(offset) > 60:
            departure = True
            departure_side = "LEFT" if offset > 0 else "RIGHT"

    # ── Draw lane fill ─────────────────────────────────────────────────
    overlay = frame.copy()
    if left_line and right_line:
        pts = np.array([
            [left_line[0],  left_line[1]],
            [left_line[2],  left_line[3]],
            [right_line[2], right_line[3]],
            [right_line[0], right_line[1]],
        ], dtype=np.int32)
        fill_color = (0, 60, 200) if departure else (0, 200, 60)
        cv2.fillPoly(overlay, [pts], fill_color)
        frame = cv2.addWeighted(frame, 0.8, overlay, 0.2, 0)

    # ── Draw lane lines ────────────────────────────────────────────────
    line_img = np.zeros_like(frame)
    for line in [left_line, right_line]:
        if line:
            cv2.line(line_img, (line[0], line[1]),
                               (line[2], line[3]), (0, 255, 0), 8)
    frame = cv2.addWeighted(frame, 0.8, line_img, 1, 0)

    # ── Info overlay ───────────────────────────────────────────────────
    if departure:
        cv2.rectangle(frame, (0, 0), (width, 70), (0, 0, 180), -1)
        cv2.putText(frame,
                    f"⚠  LANE DEPARTURE — {departure_side}",
                    (20, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (255, 255, 255), 3)
    else:
        cv2.rectangle(frame, (0, 0), (300, 40), (0, 0, 0), -1)
        cv2.putText(frame, "Lane: OK",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)

    return frame

# ── Process full video ─────────────────────────────────────────────────

cap    = cv2.VideoCapture("vehicle.mp4")
fps    = cap.get(cv2.CAP_PROP_FPS)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

out = cv2.VideoWriter(
    "output_final.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

print(f"Processing {total} frames...")
count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    out.write(process_frame(frame))
    count += 1
    if count % 200 == 0:
        print(f"  {count}/{total} ({int(count/total*100)}%)")

cap.release()
out.release()
print("\nDone! Saved as output_final.mp4")