import gradio as gr
import torch
import numpy as np
from skimage import color, transform
from PIL import Image
import os

# Fix for OpenMP error
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Import your model
from model import UNet

# --- CONFIGURATION ---
MODEL_PATH = "model_epoch_5.pth" 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- LOAD MODEL ---
def load_model():
    print("Loading model...")
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

model = load_model()

def colorize_image(input_dict):
    """
    Gradio ImageEditor sends a dictionary:
    {
        'background': The original image (numpy array),
        'layers': A list of drawing layers (RGBA numpy arrays),
        'composite': The combined image
    }
    """
    if input_dict is None:
        return None

    # 1. Get the Original Image (Background)
    # Gradio might give different data types, ensure it's numpy
    bg_image = input_dict["background"]
    
    # Check if user drew anything. The drawing is in 'layers'
    # layers[0] is usually the drawing.
    if not input_dict["layers"]:
        return bg_image # Return original if no hints

    # The drawing layer is RGBA. 
    drawing_layer = input_dict["layers"][0]

    # Resize everything to 256x256 for the model
    # We use skimage.transform.resize which returns floats [0, 1]
    bg_resized = transform.resize(bg_image, (256, 256), anti_aliasing=True)
    draw_resized = transform.resize(drawing_layer, (256, 256), anti_aliasing=True)

    # --- PREPARE INPUTS ---
    # 1. L Channel from Background
    # Handle if background is grayscale
    if len(bg_resized.shape) == 2:
        bg_resized = color.gray2rgb(bg_resized)
    elif bg_resized.shape[-1] == 4:
        bg_resized = bg_resized[:, :, :3] # Drop alpha
        
    lab_bg = color.rgb2lab(bg_resized)
    l_channel = lab_bg[:, :, 0] / 100.0

    # 2. Extract Hints from Drawing
    # draw_resized is RGBA. We look for pixels where Alpha > 0
    hint_ab = np.zeros((256, 256, 2))
    mask = np.zeros((256, 256, 1))

    # Find where user drew
    # Check alpha channel (index 3). If > 0.01, it's a drawing
    drawn_indices = np.where(draw_resized[:, :, 3] > 0.01)

    if len(drawn_indices[0]) > 0:
        for i in range(len(drawn_indices[0])):
            r = drawn_indices[0][i]
            c = drawn_indices[1][i]
            
            # Get the color the user painted (RGB)
            pixel_rgb = draw_resized[r, c, :3]
            
            # Convert that single pixel to Lab
            pixel_lab = color.rgb2lab(pixel_rgb.reshape(1, 1, 3))
            
            # Normalize and store
            hint_ab[r, c, 0] = pixel_lab[0, 0, 1] / 128.0
            hint_ab[r, c, 1] = pixel_lab[0, 0, 2] / 128.0
            mask[r, c, 0] = 1.0

    # --- INFERENCE ---
    l_tensor = torch.from_numpy(l_channel).unsqueeze(0).float()
    hint_tensor = torch.from_numpy(hint_ab).permute(2, 0, 1).float()
    mask_tensor = torch.from_numpy(mask).permute(2, 0, 1).float()
    
    input_tensor = torch.cat([l_tensor, hint_tensor, mask_tensor], dim=0).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        predicted_ab = model(input_tensor)

    # --- POST PROCESS ---
    predicted_ab = predicted_ab.squeeze(0).cpu().numpy().transpose(1, 2, 0) * 128.0
    l_channel_scaled = l_channel * 100.0 
    
    predicted_lab = np.zeros((256, 256, 3))
    predicted_lab[:, :, 0] = l_channel_scaled
    predicted_lab[:, :, 1:] = predicted_ab
    
    final_rgb = color.lab2rgb(predicted_lab)
    
    # Return as uint8 for Gradio to display correctly
    return (final_rgb * 255).astype(np.uint8)

# --- UI LAYOUT ---
with gr.Blocks(title="AI Colorizer") as demo:
    gr.Markdown("# 🎨 Interactive AI Colorizer")
    gr.Markdown("Upload a B&W image, **select a color** from the brush settings, and draw on the image to guide the AI.")
    
    with gr.Row():
        with gr.Column():
            # ImageEditor lets you upload AND draw
            input_img = gr.ImageEditor(
                label="Draw Hints Here",
                type="numpy", 
                brush=gr.Brush(colors=["#0000FF", "#FF0000", "#00FF00"], default_size=10)
            )
            run_btn = gr.Button("🎨 Colorize", variant="primary")
            
        with gr.Column():
            output_img = gr.Image(label="AI Result")

    # Connect the button
    run_btn.click(fn=colorize_image, inputs=input_img, outputs=output_img)

if __name__ == "__main__":
    demo.launch()