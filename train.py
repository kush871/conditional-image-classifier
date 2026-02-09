import os
# Fix for the "multiple OpenMP" error you saw earlier
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import glob # Helps find all files in a folder

# Import your work from Day 2 and Day 3
from dataset import ColorizationDataset
from model import UNet

# --- CONFIGURATION ---
BATCH_SIZE = 4       # Lower this to 4 or 1 if you get "Out of Memory" errors
LEARNING_RATE = 0.001
EPOCHS = 5          # How many times to loop through all images
IMAGE_FOLDER = "C:\\Users\\kushp\\Internship\\Task 1\\coco_500\\*.jpg" # CHANGE THIS to point to your image folder!

def train():
    # 1. Setup Data
    # Get a list of all .jpg files in the folder
    image_paths = glob.glob(IMAGE_FOLDER)
    
    if len(image_paths) == 0:
        print("ERROR: No images found! Check your IMAGE_FOLDER path.")
        return

    print(f"Found {len(image_paths)} images. Starting training...")

    # Create the Dataset and Loader
    dataset = ColorizationDataset(image_paths)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # 2. Setup Model, Loss, and Optimizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    model = UNet().to(device)
    
    # L1 Loss (Mean Absolute Error) is better for colorization than MSE
    # because it produces sharper, less "muddy" colors.
    criterion = nn.L1Loss()
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 3. Training Loop
    for epoch in range(EPOCHS):
        running_loss = 0.0
        
        for i, data in enumerate(dataloader):
            # Unpack data
            inputs, targets = data
            inputs, targets = inputs.to(device), targets.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward + Backward + Optimize
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if i % 10 == 0: # Print every 10 batches
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{i+1}], Loss: {loss.item():.4f}")

        # Save the model every 5 epochs (checkpointing)
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), f"model_epoch_{epoch+1}.pth")
            print(f"Saved checkpoint: model_epoch_{epoch+1}.pth")

    print("Training Complete!")
    # Save final model
    torch.save(model.state_dict(), "final_model.pth")

if __name__ == "__main__":
    train()