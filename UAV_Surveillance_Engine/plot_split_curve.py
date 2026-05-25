import matplotlib.pyplot as plt

# Data
sigmas = [15, 25, 40, 50]
v10_noisy_psnr = [18.86, 18.29, 17.70, 17.54]

clean_labels = ['V9 (Baseline)', 'V10 (AWGN Model)']
clean_psnr = [22.74, 17.40]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# --- Graph 1: Clean Comparison ---
bars = ax1.bar(clean_labels, clean_psnr, color=['#3498db', '#2ecc71'], width=0.6)
ax1.set_title('Clean Image Performance (σ=0)', fontsize=13, fontweight='bold')
ax1.set_ylabel('PSNR (dB)', fontsize=11)
ax1.set_ylim(0, 26)
ax1.grid(axis='y', linestyle='--', alpha=0.6)

# Add values on top of bars
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
            f'{height:.2f} dB', ha='center', va='bottom', fontweight='bold')

# --- Graph 2: Noisy Performance (V10) ---
ax2.plot(sigmas, v10_noisy_psnr, marker='o', linestyle='-', linewidth=2.5, color='#e67e22', label='V10-AWGN')
ax2.set_title('Robustness Under Wireless Noise (σ=15 to 50)', fontsize=13, fontweight='bold')
ax2.set_xlabel('Noise Level (Sigma)', fontsize=11)
ax2.set_ylabel('PSNR (dB)', fontsize=11)
ax2.set_ylim(15, 20)
ax2.grid(True, linestyle='--', alpha=0.6)
ax2.set_xticks(sigmas)

# Add values to points
for i, txt in enumerate(v10_noisy_psnr):
    ax2.annotate(f'{txt:.2f}', (sigmas[i], v10_noisy_psnr[i]), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('psnr_split_comparison.png', dpi=300)
print("Split plot saved as psnr_split_comparison.png")
