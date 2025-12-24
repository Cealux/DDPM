import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

class DiffusionEngine(nn.Module):
    def __init__(self, beta_start, beta_end, steps, device):
        super().__init__()
        self.device = device
        self.steps = steps
        
        self.register_buffer('beta', torch.linspace(beta_start, beta_end, steps).to(device))
        self.register_buffer('alpha', 1. - self.beta)
        self.register_buffer('alpha_cumprod', torch.cumprod(self.alpha, 0))

        self.register_buffer('sqrt_alpha_cumprod', torch.sqrt(self.alpha_cumprod))
        self.register_buffer('sqrt_one_minus_alpha_cumprod', torch.sqrt(1. - self.alpha_cumprod))
        
        self.register_buffer('sqrt_recip_alpha', torch.sqrt(1. / self.alpha))
        
        alpha_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alpha_cumprod[:-1]])
        self.register_buffer('posterior_variance', 
                             self.beta * (1. - alpha_cumprod_prev) / (1. - self.alpha_cumprod))

    def _extract(self, a, t, x_shape):
        """
        工具函数：从向量 a 中提取 t 时刻的值，并 reshape 成 (Batch, 1, 1, 1)
        以便和图片 x 进行广播运算
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, 1, 1, 1)

    def q_sample(self, x, t):
        """ 前向加噪: x_0 -> x_t """
        noise = torch.randn_like(x)
        
        sqrt_alpha_cumprod_t = self._extract(self.sqrt_alpha_cumprod, t, x.shape)
        sqrt_one_minus_alpha_cumprod_t = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x.shape)
        
        x_t = sqrt_alpha_cumprod_t * x + sqrt_one_minus_alpha_cumprod_t * noise
        return x_t, noise

    @torch.no_grad()
    def p_sample(self, x, t, t_index, model):
        """ 单步去噪: x_t -> x_{t-1} """
        beta_t = self._extract(self.beta, t, x.shape)
        sqrt_one_minus_alpha_cumprod_t = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x.shape)
        sqrt_recip_alpha_t = self._extract(self.sqrt_recip_alpha, t, x.shape)
        
        model_out = model(x, t)
        
        model_mean = sqrt_recip_alpha_t * (x - beta_t * model_out / sqrt_one_minus_alpha_cumprod_t)
        
        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, model, img_size, batch=1, start_img=None, start_t=None):
        model.eval()
        
        if start_img is None:
            img = torch.randn((batch, 3, img_size, img_size)).to(self.device)
            iterator = list(reversed(range(0, self.steps)))
        else:
            img = start_img
            iterator = list(reversed(range(0, start_t)))
            
        print(f"Sampling starting from t={iterator[0]}...")
        
        for i in tqdm(iterator):
            t = torch.full((batch,), i, device=self.device, dtype=torch.long)
            
            img = self.p_sample(img, t, i, model)
            
        img = (img + 1) * 0.5
        img = img.clamp(0, 1)
        
        return img
        
    def forward(self, x, t):
        return self.q_sample(x, t)

if __name__ == "__main__":
    img = torch.zeros(1, 3, 64, 64).cuda()
    img[:, :, 16:48, 28:36] = 1.0 # 竖线
    img[:, :, 28:36, 16:48] = 1.0 # 横线
    
    engine = DiffusionEngine(0.0001, 0.02, 1000).cuda()
    

    time_steps = [0, 100, 300, 600, 999]
    
    plt.figure(figsize=(15, 3))
    for i, t_idx in enumerate(time_steps):
        t = torch.tensor([t_idx]).long().cuda()
        
        x_t, _ = engine(img, t)
        
        ax = plt.subplot(1, len(time_steps), i + 1)
        show_img = x_t[0].permute(1, 2, 0).cpu().numpy()
        
        show_img = np.clip(show_img, 0, 1)
        
        plt.imshow(show_img)
        plt.title(f"t={t_idx}")
        plt.axis("off")
        
    plt.show()