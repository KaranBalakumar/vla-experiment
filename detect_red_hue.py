import pyrealsense2 as rs
import numpy as np
import cv2

# Callback for trackbars (does nothing)
def nothing(x):
    pass

# Create RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

# Create OpenCV windows
cv2.namedWindow('RGB Feed')
cv2.namedWindow('HSV Controls')
cv2.namedWindow('Red Mask')

# Create HSV trackbars for red color (two ranges)
cv2.createTrackbar('H Lower 1', 'HSV Controls', 0, 179, nothing)
cv2.createTrackbar('H Upper 1', 'HSV Controls', 10, 179, nothing)
cv2.createTrackbar('H Lower 2', 'HSV Controls', 170, 179, nothing)
cv2.createTrackbar('H Upper 2', 'HSV Controls', 179, 179, nothing)
cv2.createTrackbar('S Lower', 'HSV Controls', 100, 255, nothing)
cv2.createTrackbar('S Upper', 'HSV Controls', 255, 255, nothing)
cv2.createTrackbar('V Lower', 'HSV Controls', 100, 255, nothing)
cv2.createTrackbar('V Upper', 'HSV Controls', 255, 255, nothing)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        color_image = np.asanyarray(color_frame.get_data())
        color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        # color_image = cv2.medianBlur(color_image, 5)
        color_image = cv2.GaussianBlur(color_image, (5, 5), 0)
        hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

        # Get trackbar positions
        h_lower_1 = cv2.getTrackbarPos('H Lower 1', 'HSV Controls')
        h_upper_1 = cv2.getTrackbarPos('H Upper 1', 'HSV Controls')
        h_lower_2 = cv2.getTrackbarPos('H Lower 2', 'HSV Controls')
        h_upper_2 = cv2.getTrackbarPos('H Upper 2', 'HSV Controls')
        s_lower = cv2.getTrackbarPos('S Lower', 'HSV Controls')
        s_upper = cv2.getTrackbarPos('S Upper', 'HSV Controls')
        v_lower = cv2.getTrackbarPos('V Lower', 'HSV Controls')
        v_upper = cv2.getTrackbarPos('V Upper', 'HSV Controls')

        # Define two red ranges
        lower_red_1 = np.array([h_lower_1, s_lower, v_lower])
        upper_red_1 = np.array([h_upper_1, s_upper, v_upper])
        lower_red_2 = np.array([h_lower_2, s_lower, v_lower])
        upper_red_2 = np.array([h_upper_2, s_upper, v_upper])

        # Create masks for both red ranges
        mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)
        mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)
        red_mask = cv2.bitwise_or(mask1, mask2)

        # Optionally, show mean H value in the mask
        h_channel = hsv[:, :, 0]
        h_in_mask = h_channel[red_mask == 255]
        mean_h = np.mean(h_in_mask) if h_in_mask.size > 0 else 0
        std_h = np.std(h_in_mask) if h_in_mask.size > 0 else 0
        cv2.putText(color_image, f"Mean H: {mean_h:.1f}  Std: {std_h:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Show images
        cv2.imshow('RGB Feed', color_image)
        cv2.imshow('Red Mask', red_mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
