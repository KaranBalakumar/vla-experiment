import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os

# 1. Check for the JSON file containing label info
json_file = 'color_calibration.json'
if not os.path.exists(json_file):
    print(f"Error: {json_file} not found!")
    exit()

with open(json_file, 'r') as f:
    label_data = json.load(f)

# Convert to 3xn list: [means, stds, labels]
means = []
stds = []
labels = []
for item in label_data:
    means.append(item['mean_h'])
    stds.append(item['std_h'])
    labels.append(item['label'])

# 2. Read frames like rs2-detect-quads-gemini.py
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        
        if not color_frame:
            continue
        
        # Convert to numpy array
        frame = np.asanyarray(color_frame.get_data())
        
        # 3. Rotate frame 180 degrees, make a copy for display
        frame = cv2.rotate(frame, cv2.ROTATE_180)
        displayMat = frame.copy()
        
        # Apply 5x5 median blur
        blurred = cv2.medianBlur(frame, 3)
        
        # Take only the H channel (convert to HSV first)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        
        # 4. Assign labels to each pixel
        label_image = np.zeros(h_channel.shape, dtype=np.uint8)
        
        for y in range(h_channel.shape[0]):
            for x in range(h_channel.shape[1]):
                pixel_value = h_channel[y, x]
                best_label = -1
                min_distance = float('inf')
                
                for idx in range(len(means)):
                    mean = means[idx]
                    std = stds[idx]
                    
                    # Check if pixel falls within range (mean ± 2*std)
                    if abs(pixel_value - mean) <= 1 * std/15:
                        distance = abs(pixel_value - mean)
                        if distance < min_distance:
                            min_distance = distance
                            best_label = idx
                
                if best_label != -1:
                    label_image[y, x] = best_label + 1  # +1 to avoid 0 (background)
        
        # 5. Iterate through all label values
        for label_idx in range(len(labels)):
            # Create binary mask for this label
            mask = (label_image == (label_idx + 1)).astype(np.uint8) * 255
            
            # Apply 3x3 morphological dilation
            kernel = np.ones((3, 3), np.uint8)
            dilated = cv2.dilate(mask, kernel, iterations=1)
            
            # Find contours and fit rectangles
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                if cv2.contourArea(contour) > 100:  # Filter small contours
                    rect = cv2.minAreaRect(contour)
                    box = cv2.boxPoints(rect)
                    box = np.int32(box)
                    
                    # Find center
                    center = (int(rect[0][0]), int(rect[0][1]))
                    
                    # Draw red dot at center
                    cv2.circle(displayMat, center, 5, (0, 0, 255), -1)
                    
                    # Draw rectangle
                    cv2.drawContours(displayMat, [box], 0, (0, 255, 0), 2)
                    
                    # Draw label and center coordinates
                    text = f"{labels[label_idx]}: ({center[0]}, {center[1]})"
                    text_pos = (center[0] + 10, center[1] + 10)
                    cv2.putText(displayMat, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 
                                0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Display the result
        cv2.imshow('RealSense', displayMat)
        
        # 6. Continue until 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()