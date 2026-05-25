import torch
import os
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from drone_vision_core import UAVNightVisionNet, UAVImageDataset, AWGNDataset
from skimage.metrics import structural_similarity as ssim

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
    ssim_results = []
    
    print(f"{'Noise (Sigma)':<15} | {'SSIM':<10}")
    print("-" * 30)
    
    for s in sigmas:
        val_ds = AWGNDataset(val_base, sigma_range=(s, s), apply_noise=(s > 0))
        loader = DataLoader(val_ds, batch_size=1)
        
        total_ssim = 0
        with torch.no_grad():
            for low, high in loader:
                low, high = low.to(device), high.to(device)
                pred = model(low)
                
                # Convert to numpy for skimage SSIM (H, W, C)
                pred_np = pred.squeeze().cpu().permute(1, 2, 0).numpy()
                high_np = high.squeeze().cpu().permute(1, 2, 0).numpy()
                
                # Clip to [0, 1] range
                pred_np = np.clip(pred_np, 0, 1)
                high_np = np.clip(high_np, 0, 1)
                
                score = ssim(pred_np, high_np, data_range=1.0, channel_axis=2)
                total_ssim += score
                
        avg_ssim = total_ssim / len(loader)
        ssim_results.append(avg_ssim)
        label = "Clean" if s == 0 else f"Noisy ({s})"
        print(f"{label:<15} | {avg_ssim:.4f}")

    # Generate Plot
    plt.figure(figsize=(8, 5))
    plt.plot(sigmas, ssim_results, marker='s', linestyle='-', color='#e67e22', linewidth=2, markersize=8)
    plt.title("SSIM Structural Curve (Clean to Heavy Noise)", fontsize=14)
    plt.xlabel("Communication Noise Level (Sigma AWGN)", fontsize=12)
    plt.ylabel("Output SSIM (0 to 1)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.xticks(sigmas, ['Clean (0)', 'Sigma 15', 'Sigma 25', 'Sigma 40', 'Sigma 50'])
    plt.ylim(0.5, 1.0)
    
    os.makedirs("final_curves", exist_ok=True)
    plot_path = os.path.join("final_curves", "ssim_curve.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_path}")

if __name__ == "__main__":
    evaluate()
