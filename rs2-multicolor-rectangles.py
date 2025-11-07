import pyrealsense2 as rs
import numpy as np
import cv2
import json

# Load HSV ranges from color-detection.json
with open('color-detection.json', 'r') as f:
    color_ranges = json.load(f)

# Color BGR mapping for drawing
color_bgr = {
    'red': (0, 0, 255),
    'blue': (255, 0, 0),
    'green': (0, 255, 0),
    'yellow': (0, 255, 255),
    'orange': (0, 140, 255),
    'pink': (255, 0, 255)
}

# RealSense pipeline setup
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)

cv2.namedWindow('RGB Feed')
for entry in color_ranges:
    cv2.namedWindow(f"{entry['label'].capitalize()} Mask")

# Rectangle detection parameters
MIN_AREA = 1200  # Minimum area for rectangles to filter noise
APPROX_POLY_EPS = 0.02  # Polygon approximation accuracy

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        color_image = np.asanyarray(color_frame.get_data())
        color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        display_img = color_image.copy()
        blurred = cv2.GaussianBlur(color_image, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        for entry in color_ranges: 
            label = entry['label']
            bgr = color_bgr.get(label, (255, 255, 255))
            h_lower1 = entry['H_lower1']
            h_upper1 = entry['H_upper1']
            s_lower = entry['S_lower']
            s_upper = entry['S_upper']
            v_lower = entry['V_lower']
            v_upper = entry['V_upper']
            lower1 = np.array([h_lower1, s_lower, v_lower])
            upper1 = np.array([h_upper1, s_upper, v_upper])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            mask = mask1
            if 'H_lower2' in entry and 'H_upper2' in entry:
                h_lower2 = entry['H_lower2']
                h_upper2 = entry['H_upper2']
                lower2 = np.array([h_lower2, s_lower, v_lower])
                upper2 = np.array([h_upper2, s_upper, v_upper])
                mask2 = cv2.inRange(hsv, lower2, upper2)
                mask = cv2.bitwise_or(mask1, mask2)
            # Morphological operations for cleaner mask
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
            # Show mask window for this color
            cv2.imshow(f"{label.capitalize()} Mask", mask)
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA:
                    continue
                # Approximate contour to polygon
                epsilon = APPROX_POLY_EPS * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                if len(approx) == 4 and cv2.isContourConvex(approx):
                    rect = approx.reshape(4, 2)
                    # Draw rectangle
                    cv2.polylines(display_img, [rect], True, bgr, 2, cv2.LINE_AA)
                    # Center point - use simple mean for speed
                    cx = int(np.mean(rect[:, 0]))
                    cy = int(np.mean(rect[:, 1]))
                    cv2.circle(display_img, (cx, cy), 4, bgr, -1, cv2.LINE_AA)
                    cv2.putText(display_img, label, (cx + 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr, 2, cv2.LINE_AA)

        cv2.imshow('RGB Feed', display_img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
