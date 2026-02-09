import torch
import os 
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from torch.utils.data import Dataset, DataLoader
from skimage import io, color, transform
import numpy as np
import matplotlib.pyplot as plt


class ColorizationDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 1. Load Image
        img_path = self.image_paths[idx]
        rgb_img = io.imread(img_path)
        
        # Resize to standard size (e.g., 256x256) for the model
        rgb_img = transform.resize(rgb_img, (256, 256), anti_aliasing=True)

        # 2. Convert to Lab Color Space
        # output range: L [0, 100], a [-128, 127], b [-128, 127]
        lab_img = color.rgb2lab(rgb_img)
        
        # Extract channels
        # Normalize L to [0, 1] usually helps convergence
        l_channel = lab_img[:, :, 0] / 100.0 
        ab_channels = lab_img[:, :, 1:] / 128.0 # Normalize roughly to [-1, 1]

        # 3. Generate User Hints (The "Simulation")
        # We create a mask of zeros (no hints initially)
        hint_ab = np.zeros_like(ab_channels)
        mask = np.zeros((256, 256, 1))

        # Randomly decide how many hints to give (0 to 10 points)
        num_hints = np.random.randint(0, 10) 
        
        if num_hints > 0:
            # Pick random x, y coordinates
            h, w = l_channel.shape
            for _ in range(num_hints):
                rx = np.random.randint(0, h)
                ry = np.random.randint(0, w)
                
                # Copy the true color from the ground truth to the hint map
                hint_ab[rx, ry, :] = ab_channels[rx, ry, :]
                
                # Mark this spot in the mask
                mask[rx, ry, 0] = 1.0

        # 4. Prepare Tensors for PyTorch
        # Input: L (1) + Hint_ab (2) + Mask (1) = 4 Channels
        l_tensor = torch.from_numpy(l_channel).unsqueeze(0).float()
        hint_tensor = torch.from_numpy(hint_ab).permute(2, 0, 1).float()
        mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float()
        
        input_tensor = torch.cat([l_tensor, hint_tensor, mask_tensor], dim=0)
        
        # Target: The real ab channels we want to predict
        target_tensor = torch.from_numpy(ab_channels).permute(2, 0, 1).float()

        return input_tensor, target_tensor

# --- Quick Test Block ---
if __name__ == "__main__":
    # Create a dummy image for testing if you don't have a dataset yet
    dummy_img = (np.random.rand(256, 256, 3) * 255).astype(np.uint8)
    io.imsave("test_image.jpg", dummy_img)
    
    # Initialize Dataset
    dataset = ColorizationDataset(["test_image.jpg"])
    dataloader = DataLoader(dataset, batch_size=1)
    
    # Get one batch
    inputs, targets = next(iter(dataloader))
    
    print(f"Input Shape: {inputs.shape}")   # Should be [1, 4, 256, 256]
    print(f"Target Shape: {targets.shape}") # Should be [1, 2, 256, 256]
    
    # Visualization
    l_show = inputs[0, 0, :, :].numpy()
    mask_show = inputs[0, 3, :, :].numpy()
    
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.title("Grayscale Input (L)")
    plt.imshow(l_show, cmap='gray')
    
    plt.subplot(1,2,2)
    plt.title("Hint Mask (Where user 'clicked')")
    plt.imshow(mask_show, cmap='gray') # White dots = hints
    plt.show()
    
    # Clean up dummy file
    if os.path.exists("test_image.jpg"):
        os.remove("test_image.jpg")