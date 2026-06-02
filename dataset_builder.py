import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class NeuromorphicDataset(Dataset):
    def __init__(self, folder_path, num_time_bins=5):
        self.folder_path = folder_path
        self.num_bins = num_time_bins
        # List all the simulated event videos
        self.video_files = [f for f in os.listdir(folder_path) if f.endswith('.mp4')]
        
    def __len__(self):
        return len(self.video_files)
        
    def __getitem__(self, idx):
        video_name = self.video_files[idx]
        video_path = os.path.join(self.folder_path, video_name)
        
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Extract just the Green (ON) and Red (OFF) channels
            # In OpenCV, BGR format: Red is index 2, Green is index 1
            gray_events = frame[:, :, 1].astype(float) - frame[:, :, 2].astype(float)
            frames.append(gray_events)
            
        cap.release()
        
        # Convert list to a numpy array
        video_array = np.array(frames) # Shape: (Total_Frames, Height, Width)
        total_frames = video_array.shape[0]
        
        # Group frames into fixed Time Bins (Spatio-temporal aggregation)
        height, width = video_array.shape[1], video_array.shape[2]
        voxel_grid = np.zeros((self.num_bins, height, width), dtype=np.float32)
        
        frames_per_bin = total_frames // self.num_bins
        for i in range(self.num_bins):
            start_f = i * frames_per_bin
            end_f = (i + 1) * frames_per_bin if i < self.num_bins - 1 else total_frames
            # Sum up all the spikes that happened in this time window
            voxel_grid[i] = np.sum(video_array[start_f:end_f], axis=0)
            
        # Assign Labels: 0 for 'swipe' (vertical), 1 for 'wave' (horizontal)
        label = 1 if "wave" in video_name else 0
        
        # Return as PyTorch Tensors
        return torch.tensor(voxel_grid).unsqueeze(0), torch.tensor(label, dtype=torch.long)

# Test the dataset loader locally
if __name__ == "__main__":
    dataset = NeuromorphicDataset(folder_path="retina_events", num_time_bins=5)
    data_loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    for batch_x, batch_y in data_loader:
        print(f"Successfully loaded a batch!")
        print(f"Input Shape (Batch, Channels, Time_Bins, H, W): {batch_x.shape}")
        print(f"Labels Shape: {batch_y.shape} -> Labels: {batch_y.tolist()}")
        break