import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from diffusion_utils import DiffusionEngine
from unet_utils import MVTecDataset, UnetModel, CustomizableUnet

# Parameters
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
my_path = 'grid/train/good'  # Dummy data path
BATCH_SIZE = 8
EPOCHS = 500
LEARNING_RATE = 2e-5
T_end = 1000
# Diffusion parameters
BETA_START = 0.0001
BETA_END = 0.02
STEPS = 1000
# Model parameters
BASE_CHANNEL = 64
OMEGA_MIN = 0.1
OMEGA_MAX = 10000.0
UnetLayer = 5
D = 128
# Dataset and DataLoader
dataset = MVTecDataset(my_path)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
# Model, Diffusion Engine, Loss, Optimizer
model = CustomizableUnet(BASE_CHANNEL, OMEGA_MIN, OMEGA_MAX, D, UnetLayer).to(DEVICE)
diffusion_engine = DiffusionEngine(BETA_START, BETA_END, STEPS, DEVICE).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

loss_history = []
# Training Loop
for epoch in range(EPOCHS):
    model.train()
    epoch_loss_sum = 0.0
    for step, batch_data in enumerate(dataloader):
        batch_data = batch_data.to(DEVICE)
        t = torch.randint(0, T_end, (batch_data.size(0), )).long().to(DEVICE)
        x, noise = diffusion_engine(batch_data, t)
        noise_predict = model(x, t)

        loss = criterion(noise, noise_predict)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        epoch_loss_sum += loss.item()
    avg_loss = epoch_loss_sum / len(dataloader)
    loss_history.append(avg_loss)
    if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}] | Loss: {avg_loss:.6f}')
            save_path = f"ddpm_unet_{epoch+1}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"model saved to: {save_path}")

print("Training completed!")



# Visualization
plt.plot(loss_history)
plt.title("Diffusion Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.show()