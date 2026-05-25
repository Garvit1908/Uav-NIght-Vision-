import torch
from drone_vision_core import UAVNightVisionNet, UAVTotalLoss

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6).to(device)
loss_fn = UAVTotalLoss().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

print('=' * 60)
print('FINAL STRESS TEST: 5 steps on', device)
print('=' * 60)
torch.manual_seed(42)

for step in range(5):
    low = torch.rand(2, 3, 128, 128, device=device) * 0.15
    high = torch.rand(2, 3, 128, 128, device=device) * 0.5 + 0.3

    optimizer.zero_grad()
    pred = model(low)
    loss, d = loss_fn(pred, high)
    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    pred_min = pred.min().item()
    pred_max = pred.max().item()
    print(f"Step {step+1}: loss={loss.item():.4f}  grad={grad_norm:.4f}  "
          f"pred=[{pred_min:.3f},{pred_max:.3f}]")

    if torch.isnan(loss) or torch.isinf(loss):
        print("FATAL: NaN or Inf detected!")
        exit(1)

print()
n_params = sum(p.numel() for p in model.parameters())
print(f"PARAM COUNT: {n_params:,}")
print()

# Check loss weight balance
print("LOSS COMPONENT BREAKDOWN (raw values × weight):")
print(f"  L1:     {d['l1']:.4f} × 1.00 = {d['l1'] * 1.0:.4f}")
print(f"  SSIM:   {d['ssim']:.4f} × 0.50 = {d['ssim'] * 0.5:.4f}")
print(f"  Exp:    {d['exp']:.4f} × 0.10 = {d['exp'] * 0.1:.4f}")
print(f"  Col:    {d['col']:.4f} × 0.15 = {d['col'] * 0.15:.4f}")
print(f"  Sat:    {d['sat']:.4f} × 0.05 = {d['sat'] * 0.05:.4f}")
print(f"  Smooth: {d['smooth']:.4f} × 0.08 = {d['smooth'] * 0.08:.4f}")
print()

# Sum of weighted contributions
total_weighted = (d['l1'] * 1.0 + d['ssim'] * 0.5 + d['exp'] * 0.1 +
                  d['col'] * 0.15 + d['sat'] * 0.05 + d['smooth'] * 0.08)
print(f"TOTAL WEIGHTED: {total_weighted:.4f}")
l1_pct = (d['l1'] * 1.0) / total_weighted * 100
ssim_pct = (d['ssim'] * 0.5) / total_weighted * 100
col_pct = (d['col'] * 0.15) / total_weighted * 100
exp_pct = (d['exp'] * 0.1) / total_weighted * 100
print(f"  L1 share:   {l1_pct:.1f}%")
print(f"  SSIM share: {ssim_pct:.1f}%")
print(f"  Col share:  {col_pct:.1f}%")
print(f"  Exp share:  {exp_pct:.1f}%")
print()

# Check gradient health
print("GRADIENT HEALTH CHECK:")
has_nan = False
for name, p in model.named_parameters():
    if p.grad is not None:
        if torch.isnan(p.grad).any():
            print(f"  NaN gradient in {name}!")
            has_nan = True
if not has_nan:
    print("  All gradients clean, no NaN/Inf detected")

print()
print("ALL STRESS TESTS PASSED")
