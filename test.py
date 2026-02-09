import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from skimage import io, color, transform
from model import UNet

# --- CONFIGURATION ---
# CHANGE THIS if your model file has a different name
MODEL_PATH = "model_epoch_5.pth" 
# CHANGE THIS to the path of an image you actually have
TEST_IMAGE = "C:\\Users\\kushp\\Internship\\Task 1\\coco_500_L\\L_000000002988.jpg" 

def visualize():
    print("1. Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    
    # Load the weights
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"   Model loaded from {MODEL_PATH}")
    except FileNotFoundError:
        print(f"ERROR: Could not find {MODEL_PATH}. Did you run train.py?")
        return

    model.eval()

    # 2. Process the Image
    print(f"2. Loading image from {TEST_IMAGE}...")
    try:
        rgb_img = io.imread(TEST_IMAGE)
    except FileNotFoundError:
        print(f"ERROR: Could not find image at {TEST_IMAGE}")
        return

    # Handle Grayscale or RGBA images
    if len(rgb_img.shape) == 2:
        rgb_img = color.gray2rgb(rgb_img)
    if rgb_img.shape[-1] == 4:
        rgb_img = rgb_img[:, :, :3]

    # Resize
    rgb_img = transform.resize(rgb_img, (256, 256), anti_aliasing=True)
    
    # Create Lab Channels
    lab_img = color.rgb2lab(rgb_img)
    l_channel = lab_img[:, :, 0] / 100.0
    ab_channels = lab_img[:, :, 1:] / 128.0

    # 3. Simulate User Hints
    print("3. Generating hints...")
    hint_ab = np.zeros_like(ab_channels)
    mask = np.zeros((256, 256, 1))
    
    for _ in range(8): # Let's give it 8 hints this time
        rx = np.random.randint(0, 256)
        ry = np.random.randint(0, 256)
        hint_ab[rx, ry, :] = ab_channels[rx, ry, :]
        mask[rx, ry, 0] = 1.0

    # 4. Prepare Tensor
    l_tensor = torch.from_numpy(l_channel).unsqueeze(0).float()
    hint_tensor = torch.from_numpy(hint_ab).permute(2, 0, 1).float()
    mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float()
    
    input_tensor = torch.cat([l_tensor, hint_tensor, mask_tensor], dim=0).unsqueeze(0).to(device)

    # 5. Run Inference
    print("4. Running AI inference...")
    with torch.no_grad():
        predicted_ab = model(input_tensor)

    # 6. Post-process
    predicted_ab = predicted_ab.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 128.0
    l_channel_scaled = l_channel * 100.0 
    
    predicted_lab = np.zeros((256, 256, 3))
    predicted_lab[:, :, 0] = l_channel_scaled
    predicted_lab[:, :, 1:] = predicted_ab
    
    # Clip values to prevent weird color artifacts
    result_rgb = color.lab2rgb(predicted_lab)

    # 7. Plot
    print("5. Displaying results... (Look for a popup window)")
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 4, 1)
    plt.title("Grayscale Input")
    plt.imshow(l_channel, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.title("Hints (The Clicks)")
    plt.imshow(mask[:, :, 0], cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.title("AI Prediction")
    plt.imshow(result_rgb)
    plt.axis('off')

    plt.subplot(1, 4, 4)
    plt.title("Ground Truth")
    plt.imshow(rgb_img)
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# --- THIS IS THE PART THAT WAS LIKELY MISSING ---
if __name__ == "__main__":
    visualize()