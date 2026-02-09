import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        
        # --- ENCODER (Downsampling) ---
        # Input: 4 channels (L + a_hint + b_hint + mask)
        # We use "same" padding so image size doesn't shrink weirdly
        self.enc1 = self.conv_block(4, 64)
        self.pool1 = nn.MaxPool2d(2)  # 256 -> 128
        
        self.enc2 = self.conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2)  # 128 -> 64
        
        self.enc3 = self.conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2)  # 64 -> 32
        
        self.enc4 = self.conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2)  # 32 -> 16
        
        # --- BOTTLENECK ---
        self.bottleneck = self.conv_block(512, 1024)
        
        # --- DECODER (Upsampling) ---
        # We use ConvTranspose2d to "un-pool" (make image bigger)
        self.up4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.dec4 = self.conv_block(1024, 512) # 512 from upsample + 512 from enc4
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        # --- FINAL OUTPUT ---
        # Output: 2 channels (a and b)
        self.final = nn.Conv2d(64, 2, kernel_size=1) 

    def conv_block(self, in_c, out_c):
        """Helper to create a standard Conv -> ReLU -> Conv -> ReLU block"""
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # --- Encoder Pass ---
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        
        # --- Bottleneck ---
        b = self.bottleneck(p4)
        
        # --- Decoder Pass (with Skip Connections) ---
        # Skip connections (torch.cat) allow the model to remember 
        # fine details from the encoder (like edges and textures)
        d4 = self.up4(b)
        d4 = torch.cat((e4, d4), dim=1) # Concatenate
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat((e3, d3), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat((e2, d2), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat((e1, d1), dim=1)
        d1 = self.dec1(d1)
        
        # Output is ab channels. We typically want them in range [-1, 1], 
        # so Tanh is a good activation function for the final layer.
        return torch.tanh(self.final(d1))

# --- Quick Test Block ---
if __name__ == "__main__":
    # Simulate a batch of 1 image: [Batch, Channels, Height, Width]
    # Input channels = 4 (L, a_hint, b_hint, mask)
    dummy_input = torch.randn(1, 4, 256, 256)
    
    model = UNet()
    output = model(dummy_input)
    
    print(f"Input Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}") # Should be [1, 2, 256, 256]
    
    assert output.shape == (1, 2, 256, 256), "Error: Output shape is wrong!"
    print("Success! Model is ready.")