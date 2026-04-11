import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from einops import rearrange

class MVTecDataset(Dataset):
    def __init__(self, path):
        self.path = Path(__file__).parent / path
        self.files = sorted([p for p in self.path.iterdir() if p.suffix in ['.jpg', '.png']])
        self.transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, index):
        imgpath = self.files[index]
        image = Image.open(imgpath).convert('RGB')
        image = self.transform(image)
        return image
    
class SimpleModel(nn.Module):
    def __init__(self, in_channel, out_channel, k, in_feature, out_feature):
        super().__init__()
        self.conv_layer = nn.Conv2d(in_channel, out_channel, kernel_size=k, padding=int(0.5*(k-1)), stride=1)
        self.l_layer = nn.Linear(in_feature, out_feature)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.conv_layer(x)
        x = self.relu(x)
        x = torch.reshape(x, [x.size(0), -1])
        x = self.l_layer(x)
        return x

class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, time_dim, dropout=0.0):
        super().__init__()

        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.time_inj = Time_Inj(time_dim, out_c)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(p=dropout)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)

        if in_c == out_c:
            self.skip = nn.Identity()
        
        else:
            self.skip = nn.Conv2d(in_c, out_c, kernel_size=1)

    def forward(self, x, t):
        y1 = self.conv1(x)
        y1 = self.time_inj(y1, t)
        y1 = self.act(y1)
        y1 = self.dropout(y1)
        y1 = self.conv2(y1)
        return y1 + self.skip(x)

class SelfAttention(nn.Module):
    """Multi-head self-attention for spatial feature maps.
    Input:  (B, C, H, W)
    Output: (B, C, H, W)  — residual connection inside.
    """
    def __init__(self, channels, num_heads=4):
        super().__init__()
        assert channels % num_heads == 0, f"channels {channels} not divisible by num_heads {num_heads}"
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, channels * 3, 1)
        self.proj_out = nn.Conv1d(channels, channels, 1)
        # zero-init so attention starts as identity
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        # flatten spatial dims
        x_flat = self.norm(x).reshape(b, c, h * w)   # (B, C, N)
        qkv = self.qkv(x_flat)                        # (B, 3C, N)
        q, k, v = qkv.chunk(3, dim=1)                 # each (B, C, N)
        # reshape for multi-head
        head_dim = c // self.num_heads
        scale = 1.0 / math.sqrt(head_dim)
        q = q.reshape(b * self.num_heads, head_dim, h * w)
        k = k.reshape(b * self.num_heads, head_dim, h * w)
        v = v.reshape(b * self.num_heads, head_dim, h * w)
        # attention
        attn = torch.bmm(q.transpose(1, 2), k) * scale   # (B*heads, N, N)
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(v, attn.transpose(1, 2))          # (B*heads, head_dim, N)
        out = out.reshape(b, c, h * w)
        out = self.proj_out(out).reshape(b, c, h, w)
        return x + out

class UnetModel(nn.Module):
    def __init__(self, base_channel, omega_min, omega_max, D):
        super().__init__()
        self.act = nn.SiLU()
        self.time_process = nn.Sequential(Time_Embedding(omega_min, omega_max, D),
                                          nn.Linear(D, D),
                                          nn.SiLU(),
                                          nn.Linear(D, D))

        #Encoder Part
        # L1
        self.conv_l1 = nn.Conv2d(3, base_channel, 3, 1, 1)  #channel: 3 to base
        self.t_l1 = Time_Inj(D, base_channel)
        self.ds_l1 = nn.Conv2d(base_channel, base_channel, 2, 2, 0)    #downsample

        # L2
        self.conv_l2 = nn.Conv2d(base_channel, 2*base_channel, 3, 1, 1)  #channel: base to 2*base
        self.t_l2 = Time_Inj(D, 2*base_channel)
        self.ds_l2 = nn.Conv2d(2*base_channel, 2*base_channel, 2, 2, 0)    #downsample

        # L3
        self.conv_l3 = nn.Conv2d(2*base_channel, 4*base_channel, 3, 1, 1)  #channel: 2*base to 4*base
        self.t_l3 = Time_Inj(D, 4*base_channel)
        self.ds_l3 = nn.Conv2d(4*base_channel, 4*base_channel, 2, 2, 0)    #downsample

        #Mid Part
        self.conv_m = nn.Conv2d(4*base_channel, 4*base_channel, 3, 1, 1) 
        self.t_m = Time_Inj(D, 4*base_channel)

        #Decoder Part
        # R3
        self.us_r3 = nn.ConvTranspose2d(4*base_channel, 4*base_channel, 2, 2, 0) #upsample
        self.conv_r3 = nn.Conv2d(8*base_channel, 2*base_channel, 3, 1, 1)  #channel: 8*base to 2*base
        self.t_r3 = Time_Inj(D, 2*base_channel)

        # R2
        self.us_r2 = nn.ConvTranspose2d(2*base_channel, 2*base_channel, 2, 2, 0) #upsample
        self.conv_r2 = nn.Conv2d(4*base_channel, base_channel, 3, 1, 1)  #channel: 4*base to base
        self.t_r2 = Time_Inj(D, base_channel)

        # R1
        self.us_r1 = nn.ConvTranspose2d(base_channel, base_channel, 2, 2, 0)    #upsample
        self.conv_r1 = nn.Conv2d(2*base_channel, 3, 3, 1, 1)  #channel: 2*base to 3
    
    def forward(self, x, t):
        t = self.time_process(t)

        # L1
        l1_conv = self.conv_l1(x)
        l1_time = self.t_l1(l1_conv, t)
        l1_act = self.act(l1_time)
        l1_down = self.ds_l1(l1_act)

        # L2
        l2_conv = self.conv_l2(l1_down)
        l2_time = self.t_l2(l2_conv, t)
        l2_act = self.act(l2_time)
        l2_down = self.ds_l2(l2_act)

        # L3
        l3_conv = self.conv_l3(l2_down)
        l3_time = self.t_l3(l3_conv, t)
        l3_act = self.act(l3_time)
        l3_down = self.ds_l3(l3_act)

        # Mid
        m_conv = self.conv_m(l3_down)
        m_time = self.t_m(m_conv, t)
        m_act = self.act(m_time)

        # R3
        r3_us = self.us_r3(m_act)
        r3_cat = torch.cat([l3_act, r3_us], 1)
        r3_conv = self.conv_r3(r3_cat)
        r3_time = self.t_r3(r3_conv, t)
        r3_act = self.act(r3_time)

        # R2
        r2_us = self.us_r2(r3_act)
        r2_cat = torch.cat([l2_act, r2_us], 1)
        r2_conv = self.conv_r2(r2_cat)
        r2_time = self.t_r2(r2_conv, t)
        r2_act = self.act(r2_time)

        # R1
        r1_us = self.us_r1(r2_act)
        r1_cat = torch.cat([l1_act, r1_us], 1)
        r1_conv = self.conv_r1(r1_cat)
        
        return r1_conv
    
class Time_Embedding(nn.Module):
    def __init__(self, omega_min, omega_max, D):    #D is the dimension of vector t_emb, must be even
        super().__init__()
        w_idx = torch.arange(D // 2)
        self.register_buffer('omega', omega_max * (omega_min / omega_max) ** (2 * w_idx / D))
    
    def forward(self, t):
        t_broad = t.view(-1, 1)
        t_emb_pre = torch.cat([torch.cos(t_broad * self.omega).unsqueeze(-1), torch.sin(t_broad * self.omega).unsqueeze(-1)], 2)
        t_emb = rearrange(t_emb_pre, 'b h w -> b (h w)')
        return t_emb

class Time_Inj(nn.Module):
    def __init__(self, D, channels):
        super().__init__()
        self.scale = nn.Linear(D, channels)
        self.shift = nn.Linear(D, channels)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x, t):
        x = self.norm(x)

        scale = self.scale(t)
        shift = self.shift(t)

        scale = scale.unsqueeze(-1).unsqueeze(-1)
        shift = shift.unsqueeze(-1).unsqueeze(-1)
        return x * (1 + scale) + shift     

class CustomizableUnet(nn.Module):
    def __init__(self, base_channel, omega_min, omega_max, D, num_layers,
                 dropout=0.0, attn_layers=None, num_heads=4):
        """
        Args:
            attn_layers: list of layer indices (0-based) where self-attention is applied.
                         e.g. [2] = attention on the deepest encoder/decoder layer.
                         Default: attention on the last (deepest) layer only.
        """
        super().__init__()
        self.act = nn.SiLU()
        self.time_process = nn.Sequential(Time_Embedding(omega_min, omega_max, D),
                                          nn.Linear(D, D),
                                          nn.SiLU(),
                                          nn.Linear(D, D))
        
        self.num_layers = num_layers
        self.channels = [base_channel * (2**i) for i in range(num_layers)]
        if attn_layers is None:
            attn_layers = [num_layers - 1]   # default: deepest layer only
        self.attn_layers = set(attn_layers)
        
        # === Encoder ===
        self.encoder_blocks = nn.ModuleList()
        self.encoder_attns = nn.ModuleList()    # attention (or Identity)
        self.encoder_downs = nn.ModuleList()
        
        in_c = 3
        for idx, out_c in enumerate(self.channels):
            self.encoder_blocks.append(ResBlock(in_c, out_c, D, dropout))
            if idx in self.attn_layers:
                self.encoder_attns.append(SelfAttention(out_c, num_heads))
            else:
                self.encoder_attns.append(nn.Identity())
            self.encoder_downs.append(nn.Conv2d(out_c, out_c, kernel_size=4, stride=2, padding=1))
            in_c = out_c
            
        # === Mid (always has attention) ===
        mid_c = self.channels[-1]
        self.mid_block1 = ResBlock(mid_c, mid_c, D, dropout)
        self.mid_attn = SelfAttention(mid_c, num_heads)
        self.mid_block2 = ResBlock(mid_c, mid_c, D, dropout)
        
        # === Decoder ===
        self.decoder_ups = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        self.decoder_attns = nn.ModuleList()
        
        for i in range(num_layers - 1, -1, -1):
            curr_c = self.channels[i]
            self.decoder_ups.append(nn.ConvTranspose2d(curr_c, curr_c, kernel_size=2, stride=2, padding=0))
            next_c = self.channels[i-1] if i > 0 else base_channel
            self.decoder_blocks.append(ResBlock(2 * curr_c, next_c, D, dropout))
            if i in self.attn_layers:
                self.decoder_attns.append(SelfAttention(next_c, num_heads))
            else:
                self.decoder_attns.append(nn.Identity())

        self.final_conv = nn.Sequential(
            nn.GroupNorm(8, base_channel),
            nn.SiLU(),
            nn.Conv2d(base_channel, 3, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        t_emb = self.time_process(t)
        
        skip_connections = []
        
        # === Encoder ===
        for block, attn, down in zip(self.encoder_blocks, self.encoder_attns, self.encoder_downs):
            x = block(x, t_emb)
            x = attn(x)
            skip_connections.append(x)
            x = down(x)
            
        # === Mid ===
        x = self.mid_block1(x, t_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t_emb)
        
        # === Decoder ===
        for i in range(self.num_layers):
            x = self.decoder_ups[i](x)
            skip = skip_connections.pop()
            x = torch.cat([skip, x], dim=1)
            x = self.decoder_blocks[i](x, t_emb)
            x = self.decoder_attns[i](x)
            
        return self.final_conv(x)

if __name__ == "__main__":
    MyData = MVTecDataset('dummy_data')
    #model = SimpleModel(3, 16, 3, 16*64*64, 1).cuda()
    model = UnetModel().cuda()

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fun = nn.MSELoss()

    loader = DataLoader(MyData, 16, True)

    for epoch in range(30):
        for index, batch_data in enumerate(loader):
            batch_data = batch_data.cuda()
            optimizer.zero_grad()
            #print(batch_data.shape)
            prediction = model(batch_data)
            #current_size = batch_data.size(0)
            #target = torch.ones(current_size, 1).cuda()
            target = batch_data

            loss = loss_fun(prediction, target)

            loss.backward()
            optimizer.step()

            if index % 2 == 0:
                print(f'epoch: {epoch}, step:{index}, loss: {loss:.4f}')

    print(f"参数量: {sum(p.numel() for p in model.parameters())}")

    model.eval()

    with torch.no_grad():
        sample_data = next(iter(loader)).cuda()
        reconstructed = model(sample_data)

    plt.figure(figsize=(10, 4))
    for i in range(4):
        # --- 原图 ---
        ax = plt.subplot(2, 4, i + 1)

        img = sample_data[i].permute(1, 2, 0).cpu().numpy()
        plt.imshow(img)
        plt.title("Original")
        plt.axis("off")
        
        # --- 重构图 ---
        ax = plt.subplot(2, 4, i + 1 + 4)
        rec_img = reconstructed[i].permute(1, 2, 0).cpu().numpy()
        plt.imshow(rec_img)
        plt.title("Reconstructed")
        plt.axis("off")

    plt.tight_layout()
    plt.show() 

