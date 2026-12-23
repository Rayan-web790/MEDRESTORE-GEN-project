import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import math

# Define the exact lightweight U-Net backbone proposed for GTX 1060
class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.gn1 = nn.GroupNorm(min(32, in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.gn2 = nn.GroupNorm(min(32, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
    def forward(self, x, t_emb):
        h = F.silu(self.gn1(x))
        h = self.conv1(h)
        h = h + self.time_mlp(F.silu(t_emb))[:, :, None, None]
        h = F.silu(self.gn2(h))
        h = self.conv2(h)
        return h + self.shortcut(x)

class SelfAttention2D(nn.Module):
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.gn = nn.GroupNorm(min(32, channels), channels)
        self.mha = nn.MultiheadAttention(channels, num_heads, batch_first=True)
    def forward(self, x):
        b, c, h, w = x.shape
        x_norm = self.gn(x).reshape(b, c, h*w).permute(0, 2, 1)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        attn_out = attn_out.permute(0, 2, 1).reshape(b, c, h, w)
        return x + attn_out

class LightweightUNet(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, base_ch=64, time_dim=128):
        super().__init__()
        self.time_embed = nn.Sequential(SinusoidalEmbedding(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU())
        self.dose_embed = nn.Sequential(SinusoidalEmbedding(time_dim), nn.Linear(time_dim, time_dim), nn.SiLU())
        
        # Encoder
        self.init_conv = nn.Conv2d(in_channels, base_ch, 3, padding=1)
        self.enc1 = ResBlock(base_ch, base_ch, time_dim)
        self.down1 = nn.Conv2d(base_ch, base_ch*2, 3, stride=2, padding=1)  # 128 -> 64
        self.enc2 = ResBlock(base_ch*2, base_ch*2, time_dim)
        self.down2 = nn.Conv2d(base_ch*2, base_ch*4, 3, stride=2, padding=1) # 64 -> 32
        self.enc3 = ResBlock(base_ch*4, base_ch*4, time_dim)
        self.down3 = nn.Conv2d(base_ch*4, base_ch*4, 3, stride=2, padding=1) # 32 -> 16
        
        # Bottleneck (at 16x16 with attention)
        self.bot_res1 = ResBlock(base_ch*4, base_ch*4, time_dim)
        self.bot_attn = SelfAttention2D(base_ch*4, num_heads=4)
        self.bot_res2 = ResBlock(base_ch*4, base_ch*4, time_dim)
        
        # Decoder
        self.up3 = nn.ConvTranspose2d(base_ch*4, base_ch*4, 2, stride=2)  # 16 -> 32
        self.dec3 = ResBlock(base_ch*8, base_ch*4, time_dim)
        self.up2 = nn.ConvTranspose2d(base_ch*4, base_ch*2, 2, stride=2)  # 32 -> 64
        self.dec2 = ResBlock(base_ch*4, base_ch*2, time_dim)
        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, 2, stride=2)    # 64 -> 128
        self.dec1 = ResBlock(base_ch*2, base_ch, time_dim)
        
        self.out_conv = nn.Conv2d(base_ch, out_channels, 1)

    def forward(self, x, t, d):
        t_emb = self.time_embed(t) + self.dose_embed(d)
        
        h0 = self.init_conv(x)
        h1 = self.enc1(h0, t_emb)
        h2 = self.enc2(self.down1(h1), t_emb)
        h3 = self.enc3(self.down2(h2), t_emb)
        
        bot = self.bot_res1(self.down3(h3), t_emb)
        bot = self.bot_attn(bot)
        bot = self.bot_res2(bot, t_emb)
        
        up3 = self.up3(bot)
        cat3 = torch.cat([up3, h3], dim=1)
        d3 = self.dec3(cat3, t_emb)
        
        up2 = self.up2(d3)
        cat2 = torch.cat([up2, h2], dim=1)
        d2 = self.dec2(cat2, t_emb)
        
        up1 = self.up1(d2)
        cat1 = torch.cat([up1, h1], dim=1)
        d1 = self.dec1(cat1, t_emb)
        
        return self.out_conv(d1)

print("=== GPU HARDWARE & BENCHMARK AUDIT ===")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "-", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")

model = LightweightUNet(in_channels=2, out_channels=1, base_ch=64, time_dim=128).to(device)
param_count = sum(p.numel() for p in model.parameters())
print(f"Total model parameters: {param_count:,} ({param_count * 4 / (1024**2):.2f} MB in float32)")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

# Test 1: FP32 Batch Size 1, Patch 128x128
print("\n--- TEST 1: FP32 Training Step (B=1, Patch=128x128) ---")
torch.cuda.reset_peak_memory_stats(device)
torch.cuda.empty_cache()

x = torch.randn(1, 2, 128, 128, device=device)
t = torch.tensor([500.0], device=device)
d = torch.tensor([0.25], device=device)
target = torch.randn(1, 1, 128, 128, device=device)

# Warmup
for _ in range(5):
    optimizer.zero_grad()
    out = model(x, t, d)
    loss = criterion(out, target)
    loss.backward()
    optimizer.step()

# Timed benchmark
torch.cuda.synchronize()
t0 = time.time()
n_iter = 20
for _ in range(n_iter):
    optimizer.zero_grad()
    out = model(x, t, d)
    loss = criterion(out, target)
    loss.backward()
    optimizer.step()
torch.cuda.synchronize()
t_step = (time.time() - t0) / n_iter

peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024**2)
print(f"FP32 Time per step: {t_step*1000:.2f} ms ({1/t_step:.1f} steps/sec)")
print(f"FP32 Peak Memory Allocated: {peak_mem_mb:.2f} MB")
print(f"FP32 Peak Memory Reserved:  {peak_res_mb:.2f} MB")
print(f"GTX 1060 VRAM Headroom:    {6144 - peak_res_mb:.2f} MB ({100*(6144-peak_res_mb)/6144:.1f}% free)")

# Test 2: FP32 Batch Size 2, Patch 128x128 (checking if batch size 2 fits)
print("\n--- TEST 2: FP32 Training Step (B=2, Patch=128x128) ---")
torch.cuda.reset_peak_memory_stats(device)
torch.cuda.empty_cache()
x2 = torch.randn(2, 2, 128, 128, device=device)
t2 = torch.tensor([500.0, 250.0], device=device)
d2 = torch.tensor([0.25, 0.10], device=device)
target2 = torch.randn(2, 1, 128, 128, device=device)

optimizer.zero_grad()
out2 = model(x2, t2, d2)
loss2 = criterion(out2, target2)
loss2.backward()
optimizer.step()

peak_mem2 = torch.cuda.max_memory_allocated(device) / (1024**2)
peak_res2 = torch.cuda.max_memory_reserved(device) / (1024**2)
print(f"B=2 Peak Memory Allocated: {peak_mem2:.2f} MB")
print(f"B=2 Peak Memory Reserved:  {peak_res2:.2f} MB")

# Test 3: What about Full Slice 512x512 Evaluation (torch.no_grad())?
print("\n--- TEST 3: Full Slice 512x512 Evaluation Mode (no_grad) ---")
torch.cuda.reset_peak_memory_stats(device)
torch.cuda.empty_cache()
model.eval()
with torch.no_grad():
    x_full = torch.randn(1, 2, 512, 512, device=device)
    out_full = model(x_full, t, d)
peak_eval_mem = torch.cuda.max_memory_allocated(device) / (1024**2)
peak_eval_res = torch.cuda.max_memory_reserved(device) / (1024**2)
print(f"512x512 Eval Peak Memory Allocated: {peak_eval_mem:.2f} MB")
print(f"512x512 Eval Peak Memory Reserved:  {peak_eval_res:.2f} MB")
print(f"Fits in GTX 1060 VRAM during inference: {peak_eval_res < 6144}")
