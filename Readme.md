# Conditional Image Colorization with User Guidance (Internship Task 1)

Hi! This is my project for **Task 1: Conditional Image Colorization**.

The goal was to build an AI that doesn't just guess colors randomly but actually listens to the user. Imagine a black-and-white coloring book where you just tap a spot with a blue marker, and the AI instantly understands, "Oh, you want this whole object to be blue!" and fills it in perfectly.

## How It Works

Most colorization AIs are "unconditional"—they just look at a tree and guess "green." But what if it's autumn and the tree should be red?

My model uses **User Hints**. It takes two inputs:

1. **The Grayscale Image** (The shape/content).
2. **User Clicks** (Sparse color points that I give it).

It uses a **U-Net architecture** to combine these inputs. The "U-shape" of the network helps it understand the *context* (what is a chair?) while keeping the *details* (where are the edges?), allowing the color to spread naturally without bleeding over the lines.

## Tech Stack

I built this from scratch using:

* **Python 3.10** (The reliable choice for AI!)
* **PyTorch:** To build and train the U-Net brain.
* **OpenCV & Scikit-Image:** For converting images into **Lab color space** (separating Lightness from Color made the training so much more stable).
* **Streamlit:** To build the web app where you can actually draw on the images.

## Project Structure

Here is what the code looks like:


├── images/               # The training photos I used (Nature & Objects)
├── app.py                # The web app (Run this to see the magic!)
├── model.py              # The U-Net architecture code
├── dataset.py            # How I taught the model to simulate user clicks
├── train.py              # The training loop
├── model_epoch_5.pth     # The saved "brain" of the model
└── README.md             # You are reading this!


## How to Run It

I made it easy to run. Just follow these steps:

**1. Set up the environment**
I recommend using a fresh environment to avoid conflicts (I learned this the hard way!).

conda create -n task1 python=3.10 -y
conda activate task1


**2. Install dependencies**

pip install torch torchvision numpy matplotlib scikit-image opencv-python streamlit streamlit-drawable-canvas


**3. Launch the App**


streamlit run app.py



A browser window will open. Upload a B&W photo, pick a color, click on an object, and hit **Colorize**!

## My Learnings

This project taught me a lot more than just code:

* **Lab Color Space is Magic:** I learned that RGB is actually terrible for AI training because color and brightness are mixed. Converting to `Lab` (where 'L' is just grayscale) solved so many issues.
* **Tensor Shapes matter:** I spent a good amount of time debugging `RuntimeError: Expected 4-dimensional input`. I finally mastered `unsqueeze(0)`!
* **User Experience:** Building the frontend made me realize that a good model is useless if people can't interact with it easily.

## What I'd Do Next

If I had more time, I would:

* Train it on a massive dataset like **COCO** (currently it's trained on a smaller nature set).
* Add a "Eraser" tool to the GUI to fix mistakes.
* Experiment with GANs (Generative Adversarial Networks) to make the colors pop even more.

---

**Developed by Kush**
*Internship Task 1 Submission*