import os
import cv2
import numpy as np

# 1. Create the 'raw_videos' directory if it doesn't exist
os.makedirs("raw_videos", exist_ok=True)

def create_moving_object_video(filename, movement_type):
    width, height = 346, 260
    fps = 30
    duration_sec = 3
    num_frames = fps * duration_sec
    
    # Define video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_path = os.path.join("raw_videos", filename)
    out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
    
    print(f"Generating {filename}...")
    
    # Initial object positions
    x, y = width // 2, height // 2
    radius = 25
    
    for frame_idx in range(num_frames):
        # Create a clean grey background frame
        frame = np.ones((height, width, 3), dtype=np.uint8) * 128
        
        # Calculate mathematical motion based on gesture type
        if movement_type == "wave_horizontal":
            # Move left and right like a hand wave using a sine wave
            x = int(width // 2 + 100 * np.sin(2 * np.pi * frame_idx / 45))
        elif movement_type == "swipe_vertical":
            # Move up and down continuously
            y = int(height // 2 + 80 * np.sin(2 * np.pi * frame_idx / 45))
            
        # Draw a white circle (our moving object) on the frame
        cv2.circle(frame, (x, y), radius, (255, 255, 255), -1)
        
        # Write frame to video file
        out.release() if out is None else out.write(frame)
        
    out.release()
    print(f"Successfully generated {filename}!")

# Generate 2 horizontal moving videos and 2 vertical moving videos
create_moving_object_video("wave_1.mp4", "wave_horizontal")
create_moving_object_video("wave_2.mp4", "wave_horizontal")
create_moving_object_video("swipe_1.mp4", "swipe_vertical")
create_moving_object_video("swipe_2.mp4", "swipe_vertical")

print("\nFinished! Check your 'raw_videos' folder. You now have perfectly generated video assets.")