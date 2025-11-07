# ts2-detect-quads.py

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os

# Callback function for trackbars (does nothing)
def nothing(x):
    pass

def load_color_data(filename='color_calibration.json'):
    """Loads color calibration data from a JSON file."""
    if not os.path.exists(filename):
        print(f"Error: {filename} not found.")
        print("Please run the recording script first to create this file.")
        return None
    
    with open(filename, 'r') as f:
        print(f"Loading color data from {filename}...")
        data = json.load(f)
        if not data:
            print(f"Error: {filename} is empty. Please re-run the recording script.")
            return None
        return data

def find_quadrilaterals(mask):
    """Finds quadrilaterals in a given binary mask."""
    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
            
        # Approximate the contour
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        
        # Check if it is a quadrilateral (4 sides, convex)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            # Calculate center
            M = cv2.moments(approx)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = 0, 0
            quads.append({'contour': approx, 'center': (cx, cy), 'area': area})
    return quads

# --- Load Calibration Data ---
color_data = load_color_data()
if color_data is None:
    exit()

print(f"Loaded {len(color_data)} color calibrations:")
for item in color_data:
    print(f"  - {item['label']}: H={item['mean_h']:.1f} ± {item['std_h']:.1f}")

# --- RealSense Pipeline Setup ---
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
print("\nStarting RealSense pipeline... Press 'q' to quit.")
pipeline.start(config)

# Create windows
cv2.namedWindow('Detection Feed')
cv2.namedWindow('Filter Controls')
cv2.namedWindow('Color Masks')

# Create trackbars for filter parameters
cv2.createTrackbar('Filter Type', 'Filter Controls', 0, 2, nothing)  # 0=Gaussian, 1=Median, 2=Bilateral
cv2.createTrackbar('Blur Size', 'Filter Controls', 5, 15, nothing)  # Must be odd
cv2.createTrackbar('Threshold Mult', 'Filter Controls', 25, 50, nothing)  # Multiplier * 0.1
cv2.createTrackbar('Min Threshold', 'Filter Controls', 10, 50, nothing)
cv2.createTrackbar('Morph Kernel', 'Filter Controls', 3, 9, nothing)  # Must be odd
cv2.createTrackbar('Morph Iters', 'Filter Controls', 1, 1, nothing)
cv2.createTrackbar('Min Area', 'Filter Controls', 10, 500, nothing)  # * 100
cv2.createTrackbar('Max Area', 'Filter Controls', 500, 2000, nothing)  # * 100

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        # --- Preprocessing Step 1: Get and Rotate Image ---
        # This matches the preprocessing from the recording script
        color_image = np.asanyarray(color_frame.get_data())
        color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        
        # This is the image we will draw on and display
        display_image = color_image.copy()

        # --- Get filter parameters from trackbars ---
        filter_type = cv2.getTrackbarPos('Filter Type', 'Filter Controls')
        blur_size = cv2.getTrackbarPos('Blur Size', 'Filter Controls')
        threshold_mult = cv2.getTrackbarPos('Threshold Mult', 'Filter Controls') * 0.1
        min_threshold = float(cv2.getTrackbarPos('Min Threshold', 'Filter Controls'))
        morph_kernel_size = cv2.getTrackbarPos('Morph Kernel', 'Filter Controls')
        morph_iters = cv2.getTrackbarPos('Morph Iters', 'Filter Controls')
        min_area = cv2.getTrackbarPos('Min Area', 'Filter Controls') * 100
        max_area = cv2.getTrackbarPos('Max Area', 'Filter Controls') * 200
        
        # Ensure odd kernel sizes
        if blur_size % 2 == 0:
            blur_size += 1
        if morph_kernel_size % 2 == 0:
            morph_kernel_size += 1
        blur_size = max(3, blur_size)  # Minimum 3
        morph_kernel_size = max(3, morph_kernel_size)  # Minimum 3

        # --- Preprocessing Step 2: Apply selected filter ---
        if filter_type == 0:  # Gaussian
            blurred = cv2.GaussianBlur(color_image, (blur_size, blur_size), 0)
        elif filter_type == 1:  # Median
            blurred = cv2.medianBlur(color_image, blur_size)
        else:  # Bilateral
            blurred = cv2.bilateralFilter(color_image, blur_size, 75, 75)
        
        hsv_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_channel = hsv_image[:, :, 0].astype(float) # H channel (0-179)
        
        # Create a combined mask display
        combined_masks = np.zeros_like(color_image)

        # --- Color Detection and Masking ---
        # Iterate through each calibrated color
        color_idx = 0
        for color_info in color_data:
            label = color_info['label']
            mean_h = color_info['mean_h']
            std_h = color_info['std_h']
            
            # Calculate range bounds (mean ± standard deviation)
            lower_h = mean_h - std_h
            upper_h = mean_h + std_h
            
            # Handle wrap-around for hue values (0-179)
            if lower_h < 0 or upper_h > 179:
                # Wrap-around case: create two ranges
                if lower_h < 0:
                    # Range wraps at lower end: [0, upper_h] OR [180+lower_h, 179]
                    mask1 = (h_channel >= 0) & (h_channel <= upper_h)
                    mask2 = (h_channel >= (180 + lower_h)) & (h_channel <= 179)
                    mask = (mask1 | mask2).astype(np.uint8) * 255
                else:
                    # Range wraps at upper end: [lower_h, 179] OR [0, upper_h-180]
                    mask1 = (h_channel >= lower_h) & (h_channel <= 179)
                    mask2 = (h_channel >= 0) & (h_channel <= (upper_h - 180))
                    mask = (mask1 | mask2).astype(np.uint8) * 255
            else:
                # Normal case: single range [lower_h, upper_h]
                mask = ((h_channel >= lower_h) & (h_channel <= upper_h)).astype(np.uint8) * 255
            
            # --- Clean up the mask ---
            # Use morphological operations to remove noise
            kernel = np.ones((morph_kernel_size, morph_kernel_size), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
            
            # --- Apply area filtering to mask ---
            # Find all contours in the mask
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Create a new clean mask
            filtered_mask = np.zeros_like(mask)
            # Only keep contours within the area bounds
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if min_area <= area <= max_area:
                    cv2.drawContours(filtered_mask, [cnt], -1, 255, -1)  # Fill the contour
            
            # Use the filtered mask
            mask = filtered_mask
            
            # Add this mask to combined visualization (different colors for different labels)
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            color_bgr = colors[color_idx % len(colors)]
            combined_masks[mask == 255] = color_bgr
            color_idx += 1
            
            # --- Find and Draw Quadrilaterals ---
            quads = find_quadrilaterals(mask)
            
            for quad in quads:
                # Draw the quadrilateral contour on the display_image
                cv2.drawContours(display_image, [quad['contour']], -1, (0, 255, 0), 3)
                
                # Get center for the label
                cx, cy = quad['center']
                cv2.circle(display_image, (cx, cy), 5, (0, 0, 255), -1)
                
                # Put the label text with area info
                area_text = f"{label} ({int(quad['area'])})"
                cv2.putText(display_image, area_text, (cx + 10, cy), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # --- Display the final annotated image and masks ---
        cv2.imshow('Detection Feed', display_image)
        cv2.imshow('Color Masks', combined_masks)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Pipeline stopped.")