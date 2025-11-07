import pyrealsense2 as rs
import numpy as np
import cv2
import json
from threading import Thread, Lock, Event, Barrier
from queue import Queue, Empty
import time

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

# Rectangle detection parameters
MIN_AREA = 1200
APPROX_POLY_EPS = 0.02

class ColorDetectionThread(Thread):
    """Thread for detecting rectangles of a specific color"""
    def __init__(self, entry, result_queue, stop_event, frame_queue, barrier):
        super().__init__()
        self.entry = entry
        self.result_queue = result_queue
        self.stop_event = stop_event
        self.frame_queue = frame_queue
        self.barrier = barrier
        self.daemon = True
        
        self.label = entry['label']
        self.bgr = color_bgr.get(self.label, (255, 255, 255))
        
        h_lower1 = entry['H_lower1']
        h_upper1 = entry['H_upper1']
        s_lower = entry['S_lower']
        s_upper = entry['S_upper']
        v_lower = entry['V_lower']
        v_upper = entry['V_upper']
        
        self.lower1 = np.array([h_lower1, s_lower, v_lower])
        self.upper1 = np.array([h_upper1, s_upper, v_upper])
        
        h_lower2 = entry.get('H_lower2')
        h_upper2 = entry.get('H_upper2')
        self.has_second_range = h_lower2 is not None and h_upper2 is not None
        
        if self.has_second_range:
            self.lower2 = np.array([h_lower2, s_lower, v_lower])
            self.upper2 = np.array([h_upper2, s_upper, v_upper])
        
        self.morph_open_kernel = np.ones((5, 5), np.uint8)
        self.morph_close_kernel = np.ones((5, 5), np.uint8)
    
    def run(self):
        while not self.stop_event.is_set():
            try:
                # Get frame from queue (non-blocking with timeout)
                hsv = self.frame_queue.get(timeout=0.01)
                
                # Create mask
                mask1 = cv2.inRange(hsv, self.lower1, self.upper1)
                if self.has_second_range:
                    mask2 = cv2.inRange(hsv, self.lower2, self.upper2)
                    mask = cv2.bitwise_or(mask1, mask2)
                else:
                    mask = mask1
                
                # Morphological operations
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_open_kernel, iterations=1)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_close_kernel, iterations=1)

                # Find contours
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                rectangles = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < MIN_AREA:
                        continue
                    epsilon = APPROX_POLY_EPS * cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        rect = approx.reshape(4, 2)
                        cx = int(np.mean(rect[:, 0]))
                        cy = int(np.mean(rect[:, 1]))
                        rectangles.append((rect.copy(), cx, cy))
                
                # Put results in queue
                self.result_queue.put((self.label, rectangles, mask.copy()))
                
                # Wait for all threads to finish processing this frame
                try:
                    self.barrier.wait(timeout=0.1)
                except Exception:
                    pass
                
            except Empty:
                continue
            except Exception as e:
                print(f"Error in {self.label} thread: {e}")
                break

def main():
    # RealSense pipeline setup
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    
    cv2.namedWindow('RGB Feed')
    for entry in color_ranges:
        cv2.namedWindow(f"{entry['label'].capitalize()} Mask")
    
    # Create queues, events, and barrier for synchronization
    result_queues = {}
    frame_queues = {}
    stop_event = Event()
    # Barrier: wait for all color threads + main thread (n+1)
    barrier = Barrier(len(color_ranges) + 1)
    threads = []
    
    for entry in color_ranges:
        label = entry['label']
        result_queues[label] = Queue(maxsize=2)
        frame_queues[label] = Queue(maxsize=2)
        
        t = ColorDetectionThread(entry, result_queues[label], stop_event, frame_queues[label], barrier)
        t.start()
        threads.append(t)
    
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
            
            # Distribute HSV frame to all threads
            for label in frame_queues:
                try:
                    # Clear old frames and put new one
                    while not frame_queues[label].empty():
                        try:
                            frame_queues[label].get_nowait()
                        except:
                            break
                    frame_queues[label].put_nowait(hsv)
                except:
                    pass
            
            # Wait for all threads to complete processing
            try:
                barrier.wait(timeout=0.1)
            except Exception:
                pass
            
            # Collect results from all threads (they should all be ready now)
            for label in result_queues:
                while not result_queues[label].empty():
                    try:
                        label_name, rectangles, mask = result_queues[label].get_nowait()
                        bgr = color_bgr.get(label_name, (255, 255, 255))
                        
                        # Display mask
                        cv2.imshow(f"{label_name.capitalize()} Mask", mask)
                        
                        # Draw rectangles
                        for rect, cx, cy in rectangles:
                            cv2.polylines(display_img, [rect], True, bgr, 2, cv2.LINE_AA)
                            cv2.circle(display_img, (cx, cy), 4, bgr, -1, cv2.LINE_AA)
                            cv2.putText(display_img, label_name, (cx + 10, cy + 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, bgr, 2, cv2.LINE_AA)
                    except Empty:
                        break
            
            cv2.imshow('RGB Feed', display_img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    finally:
        # Stop all threads
        stop_event.set()
        
        for t in threads:
            t.join(timeout=1)
        
        pipeline.stop()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
