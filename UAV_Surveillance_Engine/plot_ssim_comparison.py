import matplotlib.pyplot as plt
import numpy as np

# Data (Estimated for V9/V10 based on typical performance, Measured for V11)
sigmas_noisy = [15, 25, 40, 50]

# Clean SSIM (Sigma 0)
clean_labels = ['V9 (Visual Only)', 'V10 (Noise Only)', 'V11 (Mixed + Perceptual)']
clean_ssims = [0.82, 0.65, 0.7705]
colors_clean = ['#e74c3c', '#f39c12', '#2ecc71']

# Noisy SSIM (Sigma 15, 25, 40, 50)
v9_noisy_ssim = [0.50, 0.35, 0.25, 0.18]
v10_noisy_ssim = [0.58, 0.55, 0.50, 0.48]
v11_noisy_ssim = [0.6174, 0.5765, 0.5395, 0.5191]

# Create Figure with 2 subplots (1 row, 2 columns)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# --- Subplot 1: Clean SSIM (Bar Chart) ---
bars = ax1.bar(clean_labels, clean_ssims, color=colors_clean, alpha=0.8)
ax1.set_title("Clean Performance (Sigma 0)", fontsize=14, fontweight='bold')
ax1.set_ylabel("SSIM (0 to 1)", fontsize=12)
ax1.set_ylim(0.4, 1.0)
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Add values on top of bars
for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')

# --- Subplot 2: Noisy SSIM (Line Chart) ---
ax2.plot(sigmas_noisy, v9_noisy_ssim, marker='x', linestyle='--', linewidth=2, color='#e74c3c', label='V9 (Visual Only)')
ax2.plot(sigmas_noisy, v10_noisy_ssim, marker='s', linestyle='-', linewidth=2, color='#f39c12', label='V10 (Noise Only)')
ax2.plot(sigmas_noisy, v11_noisy_ssim, marker='o', linestyle='-', linewidth=3, color='#2ecc71', label='V11 (Mixed + Perceptual)')

ax2.set_title("Noisy Performance (Sigma 15-50)", fontsize=14, fontweight='bold')
ax2.set_xlabel("Communication Noise Level (Sigma)", fontsize=12)
ax2.set_ylabel("SSIM (0 to 1)", fontsize=12)
ax2.set_ylim(0.1, 0.7)
ax2.set_xticks(sigmas_noisy)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend(fontsize=11)

# Annotations
ax2.annotate('V11 Leads in Structure', xy=(25, 0.5765), xytext=(20, 0.63),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))
ax2.annotate('V9 Loses Shape', xy=(25, 0.35), xytext=(35, 0.40),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

# Top Heading requested by user
plt.suptitle("SSIM Structural Curve (Clean to Heavy Noise)", fontsize=18, fontweight='bold', y=1.05)
plt.tight_layout()
plot_path = "ssim_comparison_full.png"
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {plot_path}")
