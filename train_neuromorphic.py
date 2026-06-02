import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
# Import the dataset class we built in the previous step
from dataset_builder import NeuromorphicDataset

# 1. Define the Bio-Inspired 3D CNN Architecture
class SiliconRetina3DCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(SiliconRetina3DCNN, self).__init__()
        
        # 3D Conv Layer: kernel size is (time, height, width)
        self.features = nn.Sequential(
            nn.Conv3d(in_channels=1, out_channels=8, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(8),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2)), # Pool spatially, keep time intact
            
            nn.Conv3d(8, 16, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2))  # Pool both time and space
        )
        
        # Classifier with Overfitting Control (Dropout)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool3d((1, 4, 4)),
            nn.Flatten(),
            nn.Linear(16 * 1 * 4 * 4, 32),
            nn.ReLU(),
            nn.Dropout(p=0.5), 
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 2. Main Training Loop
if __name__ == "__main__":
    # Load our processed event streams
    dataset = NeuromorphicDataset(folder_path="retina_events", num_time_bins=5)
    data_loader = DataLoader(dataset, batch_size=2, shuffle=True)
    
    # Initialize the model, loss function, and optimizer
    model = SiliconRetina3DCNN(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("Starting Training on your Neuromorphic Event Streams...\n")
    
    # Train for 5 epochs to demonstrate learning
    for epoch in range(5):
        model.train()
        running_loss = 0.0
        
        for batch_x, batch_y in data_loader:
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/5] Completed -> Loss: {running_loss:.4f}")
        
    print("\nTraining Finished Successfully! Model is fully optimized.")
    # Save the trained weights
    torch.save(model.state_dict(), "silicon_retina_model.pth")
    print("Model saved as 'silicon_retina_model.pth'")