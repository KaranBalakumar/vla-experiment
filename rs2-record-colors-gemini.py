# ts2-record-colors-fixed.py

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
    """Handles mouse events for drawing the scribble mask."""
    global drawing, scribble_points, scribble_mask
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        scribble_points = [(x, y)]
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            scribble_points.append((x, y))
            if len(scribble_points) > 1:
                # Get the frame shape from the global mask
                h, w = scribble_mask.shape
                # Ensure points are within bounds before drawing
                x1, y1 = scribble_points[-2]
                x2, y2 = scribble_points[-1]
                if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
                    cv2.line(scribble_mask, (x1, y1), (x2, y2), 255, 3)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False

def save_color_data(color_data, filename='color_calibration.json'):
    """Saves color calibration data to a JSON file."""
    with open(filename, 'w') as f:
        json.dump(color_data, f, indent=2)
    print(f"Saved {len(color_data)} color samples to {filename}")

# --- RealSense Pipeline Setup ---
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
print("Starting RealSense pipeline...")
pipeline.start(config)

# --- Clear and Rewrite Logic ---
# Per request, we start with an empty list every time,
# ensuring the JSON file is overwritten.
color_data = []
print("Starting new color calibration. Existing 'color_calibration.json' will be overwritten.")


print("\n=== RECORD MODE ===")
print("Press 'r' to start recording a new color sample.")
print("Press 'q' or 'd' to finish and quit.")

cv2.namedWindow('Camera Feed')
cv2.setMouseCallback('Camera Feed', mouse_callback)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        
        # --- Preprocessing Step 1: Get and Rotate Image ---
        color_image = np.asanyarray(color_frame.get_data())
        # Rotate the image by 180 degrees
        color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        
        # --- Preprocessing Step 2: Blur, HSV, H-Channel (for processing) ---
        blurred = cv2.GaussianBlur(color_image, (7, 7), 0)
        hsv_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_channel = hsv_image[:, :, 0]  # Extract H channel
        
        # This image is for display
        display_image = color_image.copy()
        
        # --- Record Mode Logic ---
        cv2.putText(display_image, "RECORD MODE - 'r': record, 'q'/'d': quit", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow('Camera Feed', display_image)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('r'):
            print("\n--- Recording new color sample ---")
            print("Draw on the image to select pixels. Press any key when done.")
            
            # Initialize a new mask for this sample
            scribble_mask = np.zeros(h_channel.shape, dtype=np.uint8)
            h_channel_to_sample = None # Will store the H-channel at the moment of keypress
            
            # Show live feed while drawing
            while True:
                # Get fresh frames for a "live" feel while drawing
                frames_live = pipeline.wait_for_frames()
                color_frame_live = frames_live.get_color_frame()
                if not color_frame_live:
                    continue
                
                live_image = np.asanyarray(color_frame_live.get_data())
                live_image_rotated = cv2.rotate(live_image, cv2.ROTATE_180)
                
                # We need to re-process this live frame to get the *current* H-data
                # when the user finishes drawing
                live_blurred = cv2.GaussianBlur(live_image_rotated, (7, 7), 0)
                live_hsv = cv2.cvtColor(live_blurred, cv2.COLOR_BGR2HSV)
                h_channel_to_sample = live_hsv[:, :, 0] # Continuously update

                # Create display with scribble overlay
                temp_display = live_image_rotated.copy()
                temp_display[scribble_mask == 255] = [0, 255, 0]
                cv2.imshow('Camera Feed', temp_display)
                
                # Break drawing loop on any key press
                if cv2.waitKey(30) != -1:
                    break
            
            # --- Calculate stats from the preprocessed H-channel ---
            if h_channel_to_sample is not None:
                h_values = h_channel_to_sample[scribble_mask == 255]
            else:
                h_values = [] # Should not happen, but as a safeguard
            
            if len(h_values) > 0:
                mean_h = float(np.mean(h_values))
                std_h = float(np.std(h_values))
                
                print(f"Sampled H values: Mean={mean_h:.2f}, Std Dev={std_h:.2f}")
                
                # --- MODIFIED LOGIC ---
                label = input("Enter label name (or press Enter to discard): ").strip()
                
                if label: # If the user entered a non-empty string
                    color_data.append({
                        'label': label,
                        'mean_h': mean_h,
                        'std_h': std_h
                    })
                    # Save immediately after adding
                    save_color_data(color_data) 
                    print(f"Saved: {label} with H={mean_h:.2f} ± {std_h:.2f}")
                else:
                    print("Discarded sample.")
            else:
                print("No pixels selected! Discarded sample.")
        
        elif key == ord('d') or key == ord('q'):
            print("Done recording.")
            break

finally:
    # Final save before exiting
    if len(color_data) > 0:
        print("Finalizing save...")
        save_color_data(color_data)
    else:
        print("No data recorded, exiting.")
        # If the file exists, we clear it
        if os.path.exists('color_calibration.json'):
            save_color_data([], 'color_calibration.json')

    pipeline.stop()
    cv2.destroyAllWindows()
    print("Pipeline stopped.")