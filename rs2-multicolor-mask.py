import pyrealsense2 as rs
import numpy as np
import cv2
import json

# Load HSV ranges from color-detection.json
with open('color-detection.json', 'r') as f:
    color_ranges = json.load(f)

# Prepare color display mapping for mask overlays
color_bgr = {
    'red': (0, 0, 255),
    'blue': (255, 0, 0),
    'green': (0, 255, 0),
    'yellow': (0, 255, 255),
    'orange': (0, 140, 255),
    'pink': (255, 0, 255)
}

# Start RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

cv2.namedWindow('RGB Feed')
for entry in color_ranges:
    cv2.namedWindow(f"{entry['label'].capitalize()} Mask")

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        color_image = np.asanyarray(color_frame.get_data())
        color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        color_image = cv2.GaussianBlur(color_image, (5, 5), 0)
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

        for entry in color_ranges:
            label = entry['label']
            h_lower1 = entry['H_lower1']
            h_upper1 = entry['H_upper1']
            s_lower = entry['S_lower']
            s_upper = entry['S_upper']
            v_lower = entry['V_lower']
            v_upper = entry['V_upper']
            lower1 = np.array([h_lower1, s_lower, v_lower])
            upper1 = np.array([h_upper1, s_upper, v_upper])
            mask1 = cv2.inRange(hsv, lower1, upper1)
            # Some colors (like red) may have a second range
            mask = mask1
            if 'H_lower2' in entry and 'H_upper2' in entry:
                h_lower2 = entry['H_lower2']
                h_upper2 = entry['H_upper2']
                lower2 = np.array([h_lower2, s_lower, v_lower])
                upper2 = np.array([h_upper2, s_upper, v_upper])
                mask2 = cv2.inRange(hsv, lower2, upper2)
                mask = cv2.bitwise_or(mask1, mask2)
            cv2.imshow(f"{label.capitalize()} Mask", mask)

        cv2.imshow('RGB Feed', color_image)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
