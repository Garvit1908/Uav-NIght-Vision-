import torch
import os
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from drone_vision_core import UAVNightVisionNet, UAVImageDataset, AWGNDataset

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # V11 Architecture
    model = UAVNightVisionNet(in_channels=3, dim=96, num_blocks=8).to(device)
    
    weights_path = "experiments/uav_v11_perceptual/best_uav_net.pth"
    if not os.path.exists(weights_path):
        print(f"Model not found at {weights_path}!")
        return
        
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    
    # Validation dataset (LOLv1)
    val_base = UAVImageDataset(
        low_dir="data/LOLv1/Test/input",
        high_dir="data/LOLv1/Test/target",
        patch_size=None, is_train=False
    )
    
    sigmas = [0, 15, 25, 40, 50]
    psnrs = []
    
    print(f"{'Noise (Sigma)':<15} | {'PSNR (dB)':<10}")
    print("-" * 30)
    
    for s in sigmas:
        val_ds = AWGNDataset(val_base, sigma_range=(s, s), apply_noise=(s > 0))
        loader = DataLoader(val_ds, batch_size=1)
        
        total_psnr = 0
        with torch.no_grad():
            for low, high in loader:
                low, high = low.to(device), high.to(device)
                pred = model(low)
                mse = torch.mean((pred - high) ** 2)
                psnr = 10 * torch.log10(1.0 / mse)
                total_psnr += psnr.item()
                
        avg_psnr = total_psnr / len(loader)
        psnrs.append(avg_psnr)
        label = "Clean" if s == 0 else f"Noisy ({s})"
        print(f"{label:<15} | {avg_psnr:.2f}")

    # Generate Plot
    plt.figure(figsize=(8, 5))
    plt.plot(sigmas, psnrs, marker='o', linestyle='-', color='b', linewidth=2, markersize=8)
    plt.title("PSNR Robustness Curve (Clean to Heavy Noise)", fontsize=14)
    plt.xlabel("Communication Noise Level (Sigma AWGN)", fontsize=12)
    plt.ylabel("Output PSNR (dB)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(sigmas, ['Clean (0)', 'Sigma 15', 'Sigma 25', 'Sigma 40', 'Sigma 50'])
    
    os.makedirs("final_curves", exist_ok=True)
    plot_path = os.path.join("final_curves", "psnr_curve.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    evaluate()
