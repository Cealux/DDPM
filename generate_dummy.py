import torch
from torchvision.utils import save_image
from pathlib import Path

path = Path(__file__).parent / 'dummy_data'
path.mkdir(parents=True, exist_ok=True)

for i in range(100):
    img = torch.randn(3, 64, 64)
    save_image(img, path / f'{i}.jpg')