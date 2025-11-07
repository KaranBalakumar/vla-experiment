import pyrealsense2 as rs
import numpy as np
import cv2
import json
import os

# Global variables for mouse drawing
drawing = False
scribble_points = []
scribble_mask = None

def mouse_callback(event, x, y, flags, param):
    global drawing, scribble_points, scribble_mask
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        scribble_points = [(x, y)]
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            scribble_points.append((x, y))
            if len(scribble_points) > 1:
                cv2.line(scribble_mask, scribble_points[-2], scribble_points[-1], 255, 3)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

def find_quadrilaterals(mask, color=(0,255,0)):
    # Find contours in the mask
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for cnt in contours:
        # Approximate the contour
        epsilon = 0.02 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        # Check if it is a quadrilateral (4 sides, area threshold, convex)
        if len(approx) == 4 and cv2.isContourConvex(approx) and cv2.contourArea(approx) > 1000:
            # Calculate center
            M = cv2.moments(approx)
            if M['m00'] != 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx, cy = 0, 0
            quads.append({'contour': approx, 'center': (cx, cy)})
    return quads

def load_color_data(filename='color_calibration.json'):
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            return json.load(f)
    return None

def save_color_data(color_data, filename='color_calibration.json'):
    with open(filename, 'w') as f:
        json.dump(color_data, f, indent=2)

# RealSense pipeline setup
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
print("Starting RealSense pipeline...")
pipeline.start(config)

# Load or record color calibration data
color_data = load_color_data()
record_mode = color_data is None

if record_mode:
    print("\n=== RECORD MODE ===")
    print("Press 'r' to start recording color samples")
    color_data = []
else:
    print("\n=== PLAYBACK MODE ===")
    print(f"Loaded {len(color_data)} color calibrations")
    for item in color_data:
        print(f"  - {item['label']}: H={item['mean_h']:.1f} ± {item['std_h']:.1f}")

cv2.namedWindow('Camera Feed')
if record_mode:
    cv2.setMouseCallback('Camera Feed', mouse_callback)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        color_image = np.asanyarray(color_frame.get_data())
        
        # Apply Gaussian blur then convert to HSV
        blurred = cv2.GaussianBlur(color_image, (7, 7), 0)
        hsv_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_channel = hsv_image[:, :, 0]  # Extract H channel
        
        display_image = color_image.copy()
        
        # Record mode - capture color samples
        if record_mode:
            cv2.putText(display_image, "RECORD MODE - Press 'r' to record, 'd' to finish", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('Camera Feed', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                print("\n--- Recording new color sample ---")
                print("Draw on the image to select pixels. Press any key when done.")
                
                scribble_mask = np.zeros(h_channel.shape, dtype=np.uint8)
                
                # Show live feed while drawing
                while True:
                    temp_display = display_image.copy()
                    temp_display[scribble_mask == 255] = [0, 255, 0]
                    cv2.imshow('Camera Feed', temp_display)
                    if cv2.waitKey(30) != -1:
                        break
                
                # Calculate mean and std of H values in scribbled region
                h_values = h_channel[scribble_mask == 255]
                if len(h_values) > 0:
                    mean_h = float(np.mean(h_values))
                    std_h = float(np.std(h_values))
                    
                    print(f"Mean H: {mean_h:.2f}, Std H: {std_h:.2f}")
                    print("Options: (s)ave, (n)ext (retry)")
                    
                    action = input("Enter choice: ").strip().lower()
                    
                    if action == 's':
                        label = input("Enter label name: ").strip()
                        color_data.append({
                            'label': label,
                            'mean_h': mean_h,
                            'std_h': std_h
                        })
                        save_color_data(color_data)
                        print(f"Saved: {label} with H={mean_h:.2f} ± {std_h:.2f}")
                    elif action == 'n':
                        print("Discarded sample, try again.")
                else:
                    print("No pixels selected!")
            
            elif key == ord('d'):
                if len(color_data) > 0:
                    save_color_data(color_data)
                    print(f"\nFinished recording. Saved {len(color_data)} color calibrations to file.")
                    record_mode = False
                    print("Switching to PLAYBACK MODE...")
                else:
                    print("No color data recorded yet. Press 'r' to record samples first.")
            
            elif key == ord('q'):
                break
        
        # Playback mode - detect quadrilaterals
        else:
            # First, classify each pixel to the closest color based on H channel
            height, width = h_channel.shape
            pixel_labels = np.full((height, width), -1, dtype=np.int32)  # -1 means no label
            
            # For each pixel, determine which color it belongs to
            for y in range(height):
                for x in range(width):
                    h_val = h_channel[y, x]
                    min_distance = float('inf')
                    best_label_idx = -1
                    candidates = []
                    
                    # Check all color distributions
                    for idx, color_info in enumerate(color_data):
                        mean_h = color_info['mean_h']
                        std_h = color_info['std_h']
                        
                        # Check if pixel is within mean ± std
                        lower_h = mean_h - std_h
                        upper_h = mean_h + std_h
                        
                        # Handle hue wrap-around (circular distance)
                        diff1 = abs(h_val - mean_h)
                        diff2 = 180 - diff1  # Circular distance
                        distance = min(diff1, diff2)
                        
                        # Check if within range (mean ± std)
                        if distance <= std_h:
                            candidates.append((idx, distance))
                    
                    # If multiple candidates, choose closest (or random if equal)
                    if len(candidates) > 0:
                        candidates.sort(key=lambda x: x[1])
                        if len(candidates) > 1 and candidates[0][1] == candidates[1][1]:
                            # Equal distance, choose randomly
                            best_label_idx = candidates[np.random.randint(0, 2)][0]
                        else:
                            best_label_idx = candidates[0][0]
                        pixel_labels[y, x] = best_label_idx
            
            # Now create masks for each label and find quadrilaterals
            for idx, color_info in enumerate(color_data):
                label = color_info['label']
                
                # Create mask for this label
                mask = (pixel_labels == idx).astype(np.uint8) * 255
                
                # Apply morphological operations
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                
                # Find quadrilaterals
                quads = find_quadrilaterals(mask)
                
                # Draw quadrilaterals with labels
                for quad in quads:
                    cv2.drawContours(display_image, [quad['contour']], -1, (0, 255, 0), 3)
                    cx, cy = quad['center']
                    cv2.circle(display_image, (cx, cy), 5, (0, 0, 255), -1)
                    cv2.putText(display_image, label, (cx + 10, cy), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow('Camera Feed', display_image)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Pipeline stopped.")
