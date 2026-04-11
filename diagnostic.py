"""
诊断脚本：检测模型单步去噪能力
- 如果 pred_x0 在低 t 时接近原图 → 模型已学会，问题在采样过程
- 如果 pred_x0 全是噪声 → 模型没有学到有意义的东西
"""
import torch
import matplotlib.pyplot as plt
import numpy as np
from diffusion_utils import DiffusionEngine
from unet_utils import MVTecDataset, CustomizableUnet
from torch.utils.data import DataLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "ddpm_unet_350.pth"

# --- 参数必须与训练一致 ---
BASE_CHANNEL = 48
OMEGA_MIN = 0.1
OMEGA_MAX = 10000.0
D = 128
UnetLayer = 3
DROPOUT = 0.15

print(f"Device: {DEVICE}")
print(f"Loading model from: {MODEL_PATH}")

model = CustomizableUnet(BASE_CHANNEL, OMEGA_MIN, OMEGA_MAX, D, UnetLayer, DROPOUT, attn_layers=[]).to(DEVICE)
ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
print(f"Model loaded (epoch {ckpt['epoch']+1}, loss={ckpt['loss']:.6f})")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

engine = DiffusionEngine(0.0001, 0.02, 1000, DEVICE).to(DEVICE)

dataset = MVTecDataset('cable/train/good')
loader = DataLoader(dataset, batch_size=1, shuffle=True)
img = next(iter(loader)).to(DEVICE)

def to_img(tensor):
    return ((tensor[0].permute(1, 2, 0).cpu().numpy() + 1) * 0.5).clip(0, 1)

# --- Test 1: 单步 pred_x0 ---
timesteps = [10, 50, 200, 500, 800]
fig, axes = plt.subplots(3, len(timesteps) + 1, figsize=(4 * (len(timesteps) + 1), 12))

# 原图
for row in range(3):
    axes[row, 0].imshow(to_img(img))
    axes[row, 0].set_title("Original" if row == 0 else "")
    axes[row, 0].axis('off')

axes[0, 0].set_ylabel("Noisy x_t", fontsize=12)
axes[1, 0].set_ylabel("pred_x0 (single step)", fontsize=12)
axes[2, 0].set_ylabel("eps error map", fontsize=12)

for col, t_val in enumerate(timesteps):
    t = torch.full((1,), t_val, device=DEVICE, dtype=torch.long)
    x_t, noise_gt = engine.q_sample(img, t)

    with torch.no_grad():
        eps_pred = model(x_t, t)

    # pred_x0
    sqrt_alpha = engine._extract(engine.sqrt_alpha_cumprod, t, x_t.shape)
    sqrt_1m_alpha = engine._extract(engine.sqrt_one_minus_alpha_cumprod, t, x_t.shape)
    pred_x0 = (x_t - sqrt_1m_alpha * eps_pred) / sqrt_alpha
    pred_x0 = pred_x0.clamp(-1, 1)

    # 误差
    eps_mse = ((eps_pred - noise_gt) ** 2).mean().item()
    eps_error_map = ((eps_pred - noise_gt) ** 2).mean(dim=1, keepdim=True)

    print(f"t={t_val:>4d} | eps MSE: {eps_mse:.6f} | "
          f"pred_x0 range: [{pred_x0.min():.3f}, {pred_x0.max():.3f}]")

    c = col + 1
    axes[0, c].imshow(to_img(x_t))
    axes[0, c].set_title(f"t={t_val}")
    axes[0, c].axis('off')

    axes[1, c].imshow(to_img(pred_x0))
    axes[1, c].set_title(f"MSE={eps_mse:.4f}")
    axes[1, c].axis('off')

    err_np = eps_error_map[0, 0].cpu().numpy()
    axes[2, c].imshow(err_np, cmap='hot', vmin=0, vmax=2.0)
    axes[2, c].set_title(f"max={err_np.max():.2f}")
    axes[2, c].axis('off')

plt.suptitle(f"Single-step Diagnostic | Model: {MODEL_PATH}", fontsize=14)
plt.tight_layout()
plt.savefig("diagnostic_result.png", dpi=100)
print("\nSaved to diagnostic_result.png")
plt.show()
