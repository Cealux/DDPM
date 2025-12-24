import torch
import torch.nn as nn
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
        self.transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(),transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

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

class UnetModel(nn.Module):
    def __init__(self, base_channel, omega_min, omega_max, D):
        super().__init__()
        self.relu = nn.ReLU()
        self.time_process = nn.Sequential(Time_Embedding(omega_min, omega_max, D),
                                          nn.Linear(D, D),
                                          nn.ReLU(),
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
        l1_relu = self.relu(l1_time)
        l1_down = self.ds_l1(l1_relu)

        # L2
        l2_conv = self.conv_l2(l1_down)
        l2_time = self.t_l2(l2_conv, t)
        l2_relu = self.relu(l2_time)
        l2_down = self.ds_l2(l2_relu)

        # L3
        l3_conv = self.conv_l3(l2_down)
        l3_time = self.t_l3(l3_conv, t)
        l3_relu = self.relu(l3_time)
        l3_down = self.ds_l3(l3_relu)

        # Mid
        m_conv = self.conv_m(l3_down)
        m_time = self.t_m(m_conv, t)
        m_relu = self.relu(m_time)

        # R3
        r3_us = self.us_r3(m_relu)
        r3_cat = torch.cat([l3_relu, r3_us], 1)
        r3_conv = self.conv_r3(r3_cat)
        r3_time = self.t_r3(r3_conv, t)
        r3_relu = self.relu(r3_time)

        # R2
        r2_us = self.us_r2(r3_relu)
        r2_cat = torch.cat([l2_relu, r2_us], 1)
        r2_conv = self.conv_r2(r2_cat)
        r2_time = self.t_r2(r2_conv, t)
        r2_relu = self.relu(r2_time)

        # R1
        r1_us = self.us_r1(r2_relu)
        r1_cat = torch.cat([l1_relu, r1_us], 1)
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
    def __init__(self, base_channel, omega_min, omega_max, D, num_layers):
        super().__init__()
        self.relu = nn.ReLU()
        self.time_process = nn.Sequential(Time_Embedding(omega_min, omega_max, D),
                                          nn.Linear(D, D),
                                          nn.ReLU(),
                                          nn.Linear(D, D))
        
        self.num_layers = num_layers
        self.channels = [base_channel * (2**i) for i in range(num_layers)]
        
        # Encoder
        self.encoder_convs = nn.ModuleList()
        self.encoder_times = nn.ModuleList()
        self.encoder_downs = nn.ModuleList()
        
        in_c = 3
        for out_c in self.channels:
            self.encoder_convs.append(nn.Conv2d(in_c, out_c, 3, 1, 1))
            self.encoder_times.append(Time_Inj(D, out_c))
            self.encoder_downs.append(nn.Conv2d(out_c, out_c, 2, 2, 0))
            in_c = out_c
            
        # Mid
        mid_c = self.channels[-1]
        self.mid_conv = nn.Conv2d(mid_c, mid_c, 3, 1, 1)
        self.mid_time = Time_Inj(D, mid_c)
        
        # Decoder
        self.decoder_ups = nn.ModuleList()
        self.decoder_convs = nn.ModuleList()
        self.decoder_times = nn.ModuleList()
        
        for i in range(num_layers - 1, -1, -1):
            curr_c = self.channels[i]
            self.decoder_ups.append(nn.ConvTranspose2d(curr_c, curr_c, 2, 2, 0))
            
            if i > 0:
                next_c = self.channels[i-1]
                self.decoder_convs.append(nn.Conv2d(2 * curr_c, next_c, 3, 1, 1))
                self.decoder_times.append(Time_Inj(D, next_c))
            else:
                self.decoder_convs.append(nn.Conv2d(2 * curr_c, 3, 3, 1, 1))
                
    def forward(self, x, t):
        t = self.time_process(t)
        
        skip_connections = []
        
        # Encoder
        for conv, time_inj, down in zip(self.encoder_convs, self.encoder_times, self.encoder_downs):
            x = conv(x)
            x = time_inj(x, t)
            x = self.relu(x)
            skip_connections.append(x)
            x = down(x)
            
        # Mid
        x = self.mid_conv(x)
        x = self.mid_time(x, t)
        x = self.relu(x)
        
        # Decoder
        for i in range(self.num_layers):
            x = self.decoder_ups[i](x)
            skip = skip_connections.pop()
            x = torch.cat([skip, x], 1)
            x = self.decoder_convs[i](x)
            
            if i < self.num_layers - 1:
                x = self.decoder_times[i](x, t)
                x = self.relu(x)
                
        return x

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

