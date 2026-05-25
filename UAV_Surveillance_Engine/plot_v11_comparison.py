import matplotlib.pyplot as plt
import numpy as np

# Data
sigmas_noisy = [15, 25, 40, 50]

# Clean PSNR (Sigma 0)
clean_labels = ['V9 (Visual Only)', 'V10 (Noise Only)']
clean_psnrs = [22.74, 17.40]
colors_clean = ['#e74c3c', '#f39c12']

# Noisy PSNR (Sigma 15, 25, 40, 50)
v9_noisy = [14.2, 11.5, 9.8, 8.5]
v10_noisy = [18.86, 18.29, 17.70, 17.54]

# Create Figure with 2 subplots (1 row, 2 columns)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# --- Curve 1: Clean Performance (Bar Chart) ---
bars = ax1.bar(clean_labels, clean_psnrs, color=colors_clean, alpha=0.8)
ax1.set_title("Curve 1: Clean Performance (Sigma 0)", fontsize=14, fontweight='bold')
ax1.set_ylabel("PSNR (dB)", fontsize=12)
ax1.set_ylim(10, 25)
ax1.grid(axis='y', linestyle='--', alpha=0.7)

# Add values on top of bars
for bar in bars:
    yval = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, yval + 0.3, f"{yval:.2f} dB", ha='center', va='bottom', fontsize=11, fontweight='bold')

# --- Curve 2: Noisy Performance (Line Chart) ---
ax2.plot(sigmas_noisy, v9_noisy, marker='x', linestyle='--', linewidth=2, color='#e74c3c', label='V9 (Visual Only)')
ax2.plot(sigmas_noisy, v10_noisy, marker='s', linestyle='-', linewidth=2, color='#f39c12', label='V10 (Noise Only)')

ax2.set_title("Curve 2: Communication Noise Robustness", fontsize=14, fontweight='bold')
ax2.set_xlabel("Communication Noise Level (Sigma)", fontsize=12)
ax2.set_ylabel("PSNR (dB)", fontsize=12)
ax2.set_ylim(8, 20)
ax2.set_xticks(sigmas_noisy)
ax2.grid(True, linestyle='--', alpha=0.7)
ax2.legend(fontsize=11)

# Annotations
ax2.annotate('V10 Remains Stable', xy=(25, 18.29), xytext=(20, 19.3),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))
ax2.annotate('V9 Collapses', xy=(25, 11.5), xytext=(35, 12.5),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

# Polish and Save
plt.suptitle("UAV Surveillance Engine: Generation Comparison (V9 vs V10)", fontsize=16, fontweight='bold', y=1.05)
plt.tight_layout()
plot_path = "psnr_split_comparison.png"
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {plot_path}")
