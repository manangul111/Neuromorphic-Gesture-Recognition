import torch
from torch.utils.data import DataLoader
# Import the network architecture and dataset structure we built
from train_neuromorphic import SiliconRetina3DCNN
from dataset_builder import NeuromorphicDataset

def evaluate():
    # 1. Initialize the dataset and data loader
    dataset = NeuromorphicDataset(folder_path="retina_events", num_time_bins=5)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    # 2. Recreate the 3D CNN architecture
    model = SiliconRetina3DCNN(num_classes=2)
    
  # 3. Automatically find the folder where this script is sitting
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "silicon_retina_model.pth")
    
    # Load the saved weights securely using the automatic path
    model.load_state_dict(torch.load(model_path))
    
    # Label mapping for readability
    label_map = {0: "Swipe (Vertical)", 1: "Wave (Horizontal)"}
    
    print("=== SILICON RETINA MODEL PREDICTIONS ===\n")
    
    # Disable gradient tracking for testing (saves memory and CPU power)
    with torch.no_grad():
        for idx, (batch_x, batch_y) in enumerate(data_loader):
            # Get the model's raw output logits
            outputs = model(batch_x)
            
            # Convert raw outputs to probabilities using Softmax
            probabilities = torch.softmax(outputs, dim=1)
            
            # Get the index of the highest probability (the prediction)
            prediction = torch.argmax(probabilities, dim=1).item()
            true_label = batch_y.item()
            
            video_name = dataset.video_files[idx]
            
            print(f"Video File:  {video_name}")
            print(f"True Class:  {label_map[true_label]}")
            print(f"Predicted:   {label_map[prediction]}")
            print(f"Confidence:  {probabilities[0][prediction].item() * 100:.2f}%")
            print("-" * 40)

if __name__ == "__main__":
    evaluate()