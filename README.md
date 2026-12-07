# DL- Convolutional Autoencoder for Image Denoising

## AIM
To develop a convolutional autoencoder for image denoising application.

## Problem Statement and Dataset
Noise in digital images degrades visual quality and impairs downstream computer vision tasks. The objective is to build and train a Convolutional Autoencoder (CAE) that learns to reconstruct clean images from corrupted, noisy inputs.

* **Dataset:** MNIST Handwritten Digits Dataset (`torchvision.datasets.MNIST`)
* **Image Dimensions:** 28 × 28 grayscale images (1 channel)
* **Noise Model:** Additive Gaussian Noise added to normalized pixel values and clipped to the valid `[0, 1]` range.

## DESIGN STEPS

### STEP 1:
Import the required libraries (`torch`, `torch.nn`, `torch.optim`, `torchvision`, `matplotlib`, and `torchsummary`) and set the computation device (GPU/CPU).

### STEP 2:
Load the MNIST training and testing datasets, apply tensor transformations, and create `DataLoader` batches for efficient training and evaluation.

### STEP 3:
Define a noise injection function that adds Gaussian noise to the clean input images and clamps the pixel intensities between 0 and 1.

### STEP 4:
Design the `DenoisingAutoencoder` neural network architecture using `Conv2d` and `ReLU` layers for the encoder (downsampling to a latent representation) and `ConvTranspose2d`, `ReLU`, and `Sigmoid` layers for the decoder (upsampling back to the original image dimensions).

### STEP 5:
Configure the loss function (Mean Squared Error - `MSELoss`) and optimizer (`Adam`), and train the model over multiple epochs by feeding noisy images as input and comparing the reconstructed outputs against the original clean images.

### STEP 6:
Evaluate the trained model on unseen test images, plot the training loss curve, and visually compare the Original, Noisy, and Reconstructed images.

## PROGRAM

**Name:** Keerthivasan K S  
**Register Number:** 212224230120  

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from torchsummary import summary

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load MNIST dataset
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=10, shuffle=False)

# Function to add Gaussian noise
def add_noise(inputs, noise_factor=0.5):
    noisy = inputs + noise_factor * torch.randn_like(inputs)
    return torch.clamp(noisy, 0., 1.)

# Autoencoder Definition
class DenoisingAutoencoder(nn.Module):
    def __init__(self):
        super(DenoisingAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), # [B, 64, 7, 7]
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), # [B, 32, 14, 14]
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),  # [B, 1, 28, 28]
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# Initialize model, loss function, and optimizer
model = DenoisingAutoencoder().to(device)
print("Name: Keerthivasan K S")
print("Reg no: 212224230120")
summary(model, input_size=(1, 28, 28))

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training function
epochs = 10
train_losses = []

for epoch in range(epochs):
    running_loss = 0.0
    for data, _ in train_loader:
        clean_imgs = data.to(device)
        noisy_imgs = add_noise(clean_imgs).to(device)

        outputs = model(noisy_imgs)
        loss = criterion(outputs, clean_imgs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * clean_imgs.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    train_losses.append(epoch_loss)
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.4f}")

# Visualization function
def visualize_results(model, test_loader):
    model.eval()
    with torch.no_grad():
        for data, _ in test_loader:
            clean_imgs = data.to(device)
            noisy_imgs = add_noise(clean_imgs).to(device)
            outputs = model(noisy_imgs)
            break

    clean_imgs = clean_imgs.cpu()
    noisy_imgs = noisy_imgs.cpu()
    outputs = outputs.cpu()

    fig, axes = plt.subplots(3, 10, figsize=(15, 4.5))
    for i in range(10):
        axes[0, i].imshow(clean_imgs[i].squeeze(), cmap='gray')
        axes[0, i].axis('off')
        if i == 0: axes[0, i].set_title("Original")

        axes[1, i].imshow(noisy_imgs[i].squeeze(), cmap='gray')
        axes[1, i].axis('off')
        if i == 0: axes[1, i].set_title("Noisy")

        axes[2, i].imshow(outputs[i].squeeze(), cmap='gray')
        axes[2, i].axis('off')
        if i == 0: axes[2, i].set_title("Reconstructed")

    plt.tight_layout()
    plt.show()

visualize_results(model, test_loader)
