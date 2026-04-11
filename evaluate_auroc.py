import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

from diffusion_utils import DiffusionEngine
from unet_utils import CustomizableUnet
from torchvision import transforms
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "ddpm_unet_490.pth"

TEST_DIR = "cable/test"

IMG_SIZE = 512
BASE_CHANNEL = 48
OMEGA_MIN = 0.1
OMEGA_MAX = 10000.0
D = 128
NUM_LAYERS = 3

BETA_START = 0.0001
BETA_END = 0.02
STEPS = 1000
NOISE_LEVEL = 200 

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def load_image(img_path):
    image = Image.open(img_path).convert('RGB')
    image = transform(image)
    return image.unsqueeze(0)

def compute_anomaly_score(original, reconstructed, top_k_ratio=0.01):

    original_norm = (original + 1) * 0.5
    original_norm = original_norm.clamp(0, 1)

    pixel_error = (original_norm - reconstructed) ** 2

    pixel_error = pixel_error.mean(dim=1)

    pixel_error_flat = pixel_error.view(pixel_error.size(0), -1)

    num_pixels = pixel_error_flat.size(1)
    k = max(1, int(num_pixels * top_k_ratio))

    top_k_errors, _ = torch.topk(pixel_error_flat, k, dim=1)

    score = top_k_errors.mean()
    return score.item()

def compute_anomaly_score_ssim(original, reconstructed):

    original_norm = (original + 1) * 0.5
    original_norm = original_norm.clamp(0, 1)

    l1 = torch.mean(torch.abs(original_norm - reconstructed))

    l2 = torch.mean((original_norm - reconstructed) ** 2)

    return (l1.item() + l2.item()) / 2

@torch.no_grad()
def evaluate_single_image(model, engine, img_path, noise_level=NOISE_LEVEL):

    img = load_image(img_path).to(DEVICE)

    t = torch.full((1,), noise_level, device=DEVICE).long()
    noisy_img, _ = engine.q_sample(img, t)

    recon_img = engine.sample(model, IMG_SIZE, batch=1, start_img=noisy_img, start_t=noise_level)

    score = compute_anomaly_score(img, recon_img)
    
    return score

def collect_test_samples(test_dir):
    test_path = Path(__file__).parent / test_dir
    image_paths = []
    labels = []
    
    for category_dir in test_path.iterdir():
        if not category_dir.is_dir():
            continue
            
        category_name = category_dir.name
        is_anomaly = 0 if category_name == "good" else 1
        
        for img_file in category_dir.iterdir():
            if img_file.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                image_paths.append(img_file)
                labels.append(is_anomaly)
    
    return image_paths, labels

def main():
    print("=" * 60)
    print("DDPM Anomaly Detection AUROC Evaluation")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Model: {MODEL_PATH}")
    print(f"Test Directory: {TEST_DIR}")
    print(f"Noise Level: {NOISE_LEVEL}")
    print("=" * 60)
    
    # Load model
    print("\n[1/4] Loading model...")
    model = CustomizableUnet(BASE_CHANNEL, OMEGA_MIN, OMEGA_MAX, D, NUM_LAYERS, dropout=0.0, attn_layers=[]).to(DEVICE)
    ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt['ema_model_state_dict'])
    model.eval()
    print("Model loaded successfully!")
    
    # Initialize diffusion engine
    engine = DiffusionEngine(BETA_START, BETA_END, STEPS, DEVICE).to(DEVICE)
    
    # Collect test samples
    print("\n[2/4] Collecting test samples...")
    image_paths, labels = collect_test_samples(TEST_DIR)
    print(f"Total samples: {len(image_paths)}")
    print(f"Normal samples: {labels.count(0)}")
    print(f"Anomaly samples: {labels.count(1)}")
    
    # Compute anomaly scores
    print("\n[3/4] Computing anomaly scores...")
    scores = []
    
    for img_path in tqdm(image_paths, desc="Processing images"):
        score = evaluate_single_image(model, engine, img_path)
        scores.append(score)
    
    scores = np.array(scores)
    labels = np.array(labels)
    
    # Compute AUROC
    print("\n[4/4] Computing AUROC...")
    auroc = roc_auc_score(labels, scores)
    
    print("\n" + "=" * 60)
    print(f"Results")
    print("=" * 60)
    print(f"Image-level AUROC: {auroc:.4f} ({auroc*100:.2f}%)")
    
    # Statistics
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]
    
    print(f"\nNormal sample scores: mean={normal_scores.mean():.6f}, std={normal_scores.std():.6f}")
    print(f"Anomaly sample scores: mean={anomaly_scores.mean():.6f}, std={anomaly_scores.std():.6f}")
    print("=" * 60)
    
    # Plot results
    plot_results(labels, scores, auroc)
    
    return auroc

def plot_results(labels, scores, auroc):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. ROC Curve
    fpr, tpr, thresholds = roc_curve(labels, scores)
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUROC = {auroc:.4f})')
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    axes[0].set_xlabel('False Positive Rate', fontsize=12)
    axes[0].set_ylabel('True Positive Rate', fontsize=12)
    axes[0].set_title('ROC Curve', fontsize=14)
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([0, 1])
    axes[0].set_ylim([0, 1])
    
    # 2. Anomaly Score Distribution
    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]
    
    axes[1].hist(normal_scores, bins=20, alpha=0.7, label=f'Normal (n={len(normal_scores)})', color='green')
    axes[1].hist(anomaly_scores, bins=20, alpha=0.7, label=f'Anomaly (n={len(anomaly_scores)})', color='red')
    axes[1].set_xlabel('Anomaly Score', fontsize=12)
    axes[1].set_ylabel('Count', fontsize=12)
    axes[1].set_title('Anomaly Score Distribution', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('auroc_results.png', dpi=150)
    print("\nResults saved to: auroc_results.png")
    plt.show()

if __name__ == "__main__":
    main()
