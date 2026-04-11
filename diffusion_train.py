import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from diffusion_utils import DiffusionEngine
from unet_utils import MVTecDataset, UnetModel, CustomizableUnet
from torch.amp import autocast, GradScaler
import copy
import logging
import os

# ── Logging setup ──────────────────────────────────────────────────────────────
LOG_FILE = "training.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),          # also print to console
    ],
)
logger = logging.getLogger(__name__)

# Parameters
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
my_path = 'cable/train/good'  # Dummy data path
BATCH_SIZE = 8
EPOCHS = 500
LEARNING_RATE = 1e-4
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
DROPOUT = 0.15

logger.info(f"Using device: {DEVICE}")

# Dataset and DataLoader
dataset = MVTecDataset(my_path)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
# Model, Diffusion Engine, Loss, Optimizer
model = CustomizableUnet(BASE_CHANNEL, OMEGA_MIN, OMEGA_MAX, D, UnetLayer, DROPOUT, attn_layers=[]).to(DEVICE)
ema_model = copy.deepcopy(model)
diffusion_engine = DiffusionEngine(BETA_START, BETA_END, STEPS, DEVICE).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

# ── Resume from checkpoint ─────────────────────────────────────────────────────
START_EPOCH = 0
LATEST_CKPT = "latest.pth"
loss_history = []

if os.path.exists(LATEST_CKPT):
    logger.info(f"Found checkpoint '{LATEST_CKPT}', resuming training ...")
    ckpt = torch.load(LATEST_CKPT, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    ema_model.load_state_dict(ckpt['ema_model_state_dict'])
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    START_EPOCH = ckpt['epoch'] + 1          # continue from next epoch
    loss_history = ckpt.get('loss_history', [ckpt.get('loss')])
    logger.info(f"Resumed from epoch {ckpt['epoch'] + 1}  (last loss: {ckpt['loss']:.6f})")
else:
    logger.info("No checkpoint found, starting training from scratch.")

# ── Training Loop ──────────────────────────────────────────────────────────────
logger.info(f"Training from epoch {START_EPOCH + 1} to {EPOCHS}  |  "
            f"batch_size={BATCH_SIZE}  lr={LEARNING_RATE}  steps={STEPS}")

scaler = GradScaler('cuda')

for epoch in range(START_EPOCH, EPOCHS):
    model.train()
    epoch_loss_sum = 0.0
    for step, batch_data in enumerate(dataloader):
        batch_data = batch_data.to(DEVICE)
        t = torch.randint(0, STEPS, (batch_data.size(0), )).long().to(DEVICE)

        optimizer.zero_grad()

        with autocast('cuda'):
            x, noise = diffusion_engine(batch_data, t)
            noise_predict = model(x, t)
            loss = criterion(noise, noise_predict)
            
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        diffusion_engine.ema_update(model, ema_model)
        epoch_loss_sum += loss.item()

    avg_loss = epoch_loss_sum / len(dataloader)
    loss_history.append(avg_loss)

    model_state_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'ema_model_state_dict': ema_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': avg_loss,
        'loss_history': loss_history,
        'BETA_START': BETA_START,
        'BETA_END': BETA_END,
        'STEPS': STEPS,
        'BASE_CHANNEL': BASE_CHANNEL,
        'OMEGA_MIN': OMEGA_MIN,
        'OMEGA_MAX': OMEGA_MAX,
        'D': D,
        'UnetLayer': UnetLayer,
    }

    torch.save(model_state_dict, LATEST_CKPT)
    logger.info(f"Epoch [{epoch + 1:>4}/{EPOCHS}] | Loss: {avg_loss:.6f}")

    if (epoch + 1) % 50 == 0:
        save_path = f"ddpm_unet_{epoch + 1}.pth"
        torch.save(model_state_dict, save_path)
        logger.info(f"Checkpoint saved → {save_path}")

logger.info("Training completed!")

# ── Visualization ──────────────────────────────────────────────────────────────
plt.plot(loss_history)
plt.title("Diffusion Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.show()
