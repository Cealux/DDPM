import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

def cosine_beta_schedule(steps):
    """
    Cosine schedule from "Improved DDPM" (Nichol & Dhariwal, 2021).
    alpha_bar(t) = cos((t/T + 0.008) / 1.008 * pi/2)^2
    beta_t = 1 - alpha_bar(t) / alpha_bar(t-1), clamped to [0, 0.999]
    """
    t = np.linspace(0, steps, steps + 1)
    alpha_bar = np.cos((t / steps + 0.008) / 1.008 * np.pi / 2) ** 2
    alpha_bar = alpha_bar / alpha_bar[0]          # normalize so alpha_bar[0] = 1
    betas = 1 - alpha_bar[1:] / alpha_bar[:-1]   # beta_t = 1 - alpha_bar_t / alpha_bar_{t-1}
    betas = np.clip(betas, 0, 0.999)
    return torch.tensor(betas, dtype=torch.float32)


class DiffusionEngine(nn.Module):
    def __init__(self, beta_start, beta_end, steps, device):
        super().__init__()
        self.device = device
        self.steps = steps
        
        self.register_buffer('beta', cosine_beta_schedule(steps).to(device))
        self.register_buffer('alpha', 1. - self.beta)
        self.register_buffer('alpha_cumprod', torch.cumprod(self.alpha, 0))

        self.register_buffer('sqrt_alpha_cumprod', torch.sqrt(self.alpha_cumprod))
        self.register_buffer('sqrt_one_minus_alpha_cumprod', torch.sqrt(1. - self.alpha_cumprod))
        
        self.register_buffer('sqrt_recip_alpha', torch.sqrt(1. / self.alpha))

        # Fixed 3x3 gaussian kernel used to smooth training noise in q_sample.
        gaussian_kernel = torch.tensor([[1.0, 2.0, 1.0],
                        [2.0, 4.0, 2.0],
                        [1.0, 2.0, 1.0]])
        gaussian_kernel = gaussian_kernel / gaussian_kernel.sum()
        self.register_buffer('noise_blur_kernel', gaussian_kernel.view(1, 1, 3, 3))
        
        alpha_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alpha_cumprod[:-1]])
        self.register_buffer('posterior_variance', 
                             self.beta * (1. - alpha_cumprod_prev) / (1. - self.alpha_cumprod))

        # Posterior mean coefficients:
        # coef1 = sqrt(alpha_bar_{t-1}) * beta_t / (1 - alpha_bar_t)
        # coef2 = sqrt(alpha_t) * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        self.register_buffer('posterior_mean_coef1',
                             self.beta * torch.sqrt(alpha_cumprod_prev) / (1. - self.alpha_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alpha_cumprod_prev) * torch.sqrt(self.alpha) / (1. - self.alpha_cumprod))

    def _blur_noise(self, noise):
        channels = noise.shape[1]
        kernel = self.noise_blur_kernel.expand(channels, 1, 3, 3)
        return F.conv2d(noise, kernel, padding=1, groups=channels)

    def _extract(self, a, t, x_shape):
      
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, 1, 1, 1)

    def q_sample(self, x, t):
        noise = torch.randn_like(x)
        sqrt_alpha_cumprod_t = self._extract(self.sqrt_alpha_cumprod, t, x.shape)
        sqrt_one_minus_alpha_cumprod_t = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x.shape)
        x_t = sqrt_alpha_cumprod_t * x + sqrt_one_minus_alpha_cumprod_t * noise
        return x_t, noise
    
    def ema_update(self, model, ema_model, decay=0.9999):
        with torch.no_grad():
            model_params = dict(model.named_parameters())
            ema_params = dict(ema_model.named_parameters())
            
            for name in model_params.keys():
                ema_params[name].data.mul_(decay).add_(model_params[name].data, alpha=1 - decay)

    @torch.no_grad()
    def p_sample(self, x, t, t_index, model):
        # Step 1: model predicts the noise eps at timestep t
        eps_pred = model(x, t)

        # Step 2: recover x_0 from x_t and eps_pred
        # x_0 = (x_t - sqrt(1-alpha_bar_t) * eps) / sqrt(alpha_bar_t)
        sqrt_alpha_cumprod_t = self._extract(self.sqrt_alpha_cumprod, t, x.shape)
        sqrt_one_minus_alpha_cumprod_t = self._extract(self.sqrt_one_minus_alpha_cumprod, t, x.shape)
        pred_x0 = (x - sqrt_one_minus_alpha_cumprod_t * eps_pred) / sqrt_alpha_cumprod_t
        # Clamp x_0 to valid image range to prevent error accumulation over 1000 steps
        pred_x0 = pred_x0.clamp(-1, 1)

        # Step 3: compute posterior mean via q(x_{t-1} | x_t, x_0)
        # mu = coef1 * x_0 + coef2 * x_t
        posterior_mean_coef1 = self._extract(self.posterior_mean_coef1, t, x.shape)
        posterior_mean_coef2 = self._extract(self.posterior_mean_coef2, t, x.shape)
        model_mean = posterior_mean_coef1 * pred_x0 + posterior_mean_coef2 * x

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = self._extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, model, img_size, batch, start_img=None, start_t=None):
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
    img[:, :, 16:48, 28:36] = 1.0
    img[:, :, 28:36, 16:48] = 1.0
    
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