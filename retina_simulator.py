import os
import cv2
import numpy as np

# 1. Create an output directory for our event data visualization
os.makedirs("retina_events", exist_ok=True)

def simulate_retina(video_name):
    video_path = os.path.join("raw_videos", video_name)
    cap = cv2.VideoCapture(video_path)
    
    # Read the very first frame to establish a baseline brightness
    ret, first_frame = cap.read()
    if not ret:
        print(f"Error reading {video_name}")
        return
        
    # Convert to grayscale (the retina doesn't care about RGB color for motion edges)
    prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY).astype(float)
    
    # We will save the visual tracking of spikes as a new video
    height, width = prev_gray.shape
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_path = os.path.join("retina_events", f"events_{video_name}")
    out = cv2.VideoWriter(out_path, fourcc, 30, (width, height))
    
    print(f"Processing {video_name} through the Silicon Retina pipeline...")
    
    # Threshold: How much must brightness change before a neuron fires a spike?
    THRESHOLD = 20 

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(float)
        
        # Calculate the direct difference in brightness from the last frame
        brightness_diff = gray - prev_gray
        
        # Create an empty, completely pitch-black frame for our spikes
        # (Black = no movement, no data transmitted)
        event_frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Condition 1: Brightness went UP (ON Polarity) -> Turn pixel GREEN
        event_frame[brightness_diff > THRESHOLD] = [0, 255, 0]
        
        # Condition 2: Brightness went DOWN (OFF Polarity) -> Turn pixel RED
        event_frame[brightness_diff < -THRESHOLD] = [0, 0, 255]
        
        # Write this sparse frame to our output video
        out.write(event_frame)
        
        # Update our memory for the next frame transition
        prev_gray = gray

    cap.release()
    out.release()
    print(f"Successfully created neuromorphic event stream: {out_path}")

# Run all 4 generated videos through our biological retina layer
simulate_retina("wave_1.mp4")
simulate_retina("wave_2.mp4")
simulate_retina("swipe_1.mp4")
simulate_retina("swipe_2.mp4")