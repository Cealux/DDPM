import torch
import matplotlib.pyplot as plt
import numpy as np
from diffusion_utils import DiffusionEngine
from unet_utils import MVTecDataset, CustomizableUnet
from torch.utils.data import DataLoader
import torchvision.transforms.functional as TF

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "latest.pth" 

IMG_SIZE = 512
BASE_CHANNEL = 48
OMEGA_MIN = 0.1
OMEGA_MAX = 10000.0
D = 128
NUM_LAYERS = 3
NOISE_LEVEL = 999

def show_tensor(tensor, title, cmap=None):
    img = tensor[0].permute(1, 2, 0).cpu().numpy()
    if img.shape[2] == 1:
        plt.imshow(img[:,:,0], cmap=cmap)
    else:
        plt.imshow(img)
    plt.title(title)
    plt.axis('off')

def main():
    print(f"Loading model... Device: {DEVICE}")
    model = CustomizableUnet(BASE_CHANNEL, OMEGA_MIN, OMEGA_MAX, D, NUM_LAYERS, dropout=0.0, attn_layers=[]).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    
    print("Weights loaded successfully!")


    model.eval()

    engine = DiffusionEngine(0.0001, 0.02, 1000, DEVICE).to(DEVICE)

    dataset = MVTecDataset('cable/test/missing_cable')
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    defect_img = next(iter(loader)).to(DEVICE)
    
    # Step A: Forward
    t_start = torch.full((1,), NOISE_LEVEL, device=DEVICE).long()
    noisy_img, _ = engine.q_sample(defect_img, t_start)
    #noisy_img = defect_img

    # Step B: Reverse
    print(f"Reconstructing (from t={NOISE_LEVEL} down to 0)...")
    recon_img = engine.sample(model, IMG_SIZE, batch=1, start_img=noisy_img, start_t=NOISE_LEVEL)

    defect_img_display = (defect_img + 1) * 0.5
    defect_img_display = defect_img_display.clamp(0, 1)

    residual = defect_img_display - recon_img
    lum = 0.299 * residual[:, 0:1] + 0.587 * residual[:, 1:2] + 0.114 * residual[:, 2:3]
    chroma_residual = residual - lum.repeat(1, 3, 1, 1)
    diff_map = torch.norm(chroma_residual, p=2, dim=1, keepdim=True)
    
    #diff_map = torch.abs(defect_img_display - recon_img).mean(dim=1, keepdim=True)
    
    #diff_map = TF.gaussian_blur(diff_map, kernel_size=25, sigma=5.0)

    #diff_map = diff_map**0.5

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    show_tensor(defect_img_display, "Input (Defect)")

    #plt.subplot(1, 3, 1)

    #noisy_display = (noisy_img + 1) * 0.5
    #show_tensor(noisy_display, f"Noisy Input (t={NOISE_LEVEL})")

    plt.subplot(1, 3, 2)
    show_tensor(recon_img, "AI Reconstructed (Healed)")

    plt.subplot(1, 3, 3)

    show_tensor(diff_map, "Anomaly Heatmap", cmap='jet') 

    print("Done! Please check the popped-up result images.")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()