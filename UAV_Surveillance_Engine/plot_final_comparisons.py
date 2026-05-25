import matplotlib.pyplot as plt
import os

# --- Data ---
sigmas = [0, 15, 25, 40, 50]

# PSNR Data
psnr_clean_model = [22.74, 14.2, 11.5, 9.8, 8.5] # V9
psnr_mixed_model = [21.09, 19.06, 18.38, 17.93, 17.72] # V11

# SSIM Data
ssim_clean_model = [0.82, 0.50, 0.35, 0.25, 0.18] # V9
ssim_mixed_model = [0.7705, 0.6162, 0.5765, 0.5394, 0.5197] # V11

# Ensure directory exists
os.makedirs("final_curves", exist_ok=True)

# --- Plot 1: PSNR Comparison ---
plt.figure(figsize=(8, 5))
plt.plot(sigmas, psnr_clean_model, marker='x', linestyle='--', color='#e74c3c', linewidth=2, markersize=8, label='Clean')
plt.plot(sigmas, psnr_mixed_model, marker='o', linestyle='-', color='#2ecc71', linewidth=2, markersize=8, label='Mixed Conditions')

plt.title("PSNR Comparison (Clean vs Mixed Conditions)", fontsize=14)
plt.xlabel("Communication Noise Level (Sigma AWGN)", fontsize=12)
plt.ylabel("Output PSNR (dB)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(sigmas, ['Clean (0)', 'Sigma 15', 'Sigma 25', 'Sigma 40', 'Sigma 50'])
plt.legend(fontsize=11)

psnr_path = os.path.join("final_curves", "psnr_comparison_clean_vs_mixed.png")
plt.savefig(psnr_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {psnr_path}")
plt.close()

# --- Plot 2: SSIM Comparison ---
plt.figure(figsize=(8, 5))
plt.plot(sigmas, ssim_clean_model, marker='x', linestyle='--', color='#e74c3c', linewidth=2, markersize=8, label='Clean')
plt.plot(sigmas, ssim_mixed_model, marker='o', linestyle='-', color='#2ecc71', linewidth=2, markersize=8, label='Mixed Conditions')

plt.title("SSIM Structural Comparison (Clean vs Mixed Conditions)", fontsize=14)
plt.xlabel("Communication Noise Level (Sigma AWGN)", fontsize=12)
plt.ylabel("Output SSIM (0 to 1)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.xticks(sigmas, ['Clean (0)', 'Sigma 15', 'Sigma 25', 'Sigma 40', 'Sigma 50'])
plt.ylim(0.1, 1.0)
plt.legend(fontsize=11)

ssim_path = os.path.join("final_curves", "ssim_comparison_clean_vs_mixed.png")
plt.savefig(ssim_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {ssim_path}")
plt.close()
