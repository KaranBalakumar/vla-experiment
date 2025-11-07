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

def load_color_data(filename='color_calibration.json'):
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            return json.load(f)
    return []

def save_color_data(color_data, filename='color_calibration.json'):
    with open(filename, 'w') as f:
        json.dump(color_data, f, indent=2)

# RealSense pipeline setup
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
print("Starting RealSense pipeline...")
pipeline.start(config)

# Load existing color calibration data
color_data = load_color_data()
print(f"\n=== COLOR CALIBRATION RECORDING ===")
print(f"Currently {len(color_data)} colors in calibration file")
print("Press 'r' to record new color sample")
print("Press 'd' to finish and save")
print("Press 'q' to quit\n")

cv2.namedWindow('Camera Feed')
cv2.setMouseCallback('Camera Feed', mouse_callback)

try:
    while True:
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        color_image = np.asanyarray(color_frame.get_data())
        
        # Rotate image by 180 degrees
        color_image = cv2.rotate(color_image, cv2.ROTATE_180)
        
        # Apply Gaussian blur then convert to HSV
        blurred = cv2.GaussianBlur(color_image, (7, 7), 0)
        hsv_image = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        h_channel = hsv_image[:, :, 0]  # Extract H channel
        
        display_image = color_image.copy()
        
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
                    print(f"Total colors in calibration: {len(color_data)}")
                elif action == 'n':
                    print("Discarded sample, try again.")
            else:
                print("No pixels selected!")
        
        elif key == ord('d'):
            save_color_data(color_data)
            print(f"\nFinished recording. Saved {len(color_data)} color calibrations to file.")
            print("Exiting...")
            break
        
        elif key == ord('q'):
            print("\nExiting without final save...")
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
    print("Pipeline stopped.")
