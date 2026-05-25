import matplotlib.pyplot as plt
import os
import re

log_path = "experiments/uav_v11_perceptual/training_logs.txt"
epochs = []
train_loss = []
val_epochs = []
val_psnr = []

if os.path.exists(log_path):
    with open(log_path, 'r') as f:
        for line in f:
            # Parse Epoch
            ep_match = re.search(r"Epoch:\s*(\d+)", line)
            if not ep_match:
                continue
            ep = int(ep_match.group(1))
            
            # Parse Train Loss
            tr_match = re.search(r"Train:\s*([\d\.]+)", line)
            if tr_match:
                epochs.append(ep)
                train_loss.append(float(tr_match.group(1)))
            
            # Parse Val PSNR
            val_match = re.search(r"Val PSNR:\s*([\d\.]+)", line)
            if val_match:
                val_epochs.append(ep)
                val_psnr.append(float(val_match.group(1)))

    if len(epochs) > 0:
        # Create dual-axis plot
        fig, ax1 = plt.subplots(figsize=(10, 6))

        color1 = '#e74c3c'
        ax1.set_xlabel('Training Epochs', fontsize=12)
        ax1.set_ylabel('Total Loss (Perceptual + Charbonnier)', color=color1, fontsize=12)
        ax1.plot(epochs, train_loss, color=color1, linewidth=2, alpha=0.8, label='Training Loss')
        ax1.tick_params(axis='y', labelcolor=color1)
        ax1.grid(True, linestyle='--', alpha=0.5)

        ax2 = ax1.twinx()  
        color2 = '#2ecc71'
        ax2.set_ylabel('Validation PSNR (dB)', color=color2, fontsize=12)  
        ax2.plot(val_epochs, val_psnr, color=color2, linewidth=2.5, marker='o', markersize=4, label='Validation PSNR')
        ax2.tick_params(axis='y', labelcolor=color2)

        # Annotations
        plt.title("Model Convergence: Training Loss vs Validation PSNR", fontsize=15, fontweight='bold')
        fig.tight_layout()

        os.makedirs("final_curves", exist_ok=True)
        plot_path = os.path.join("final_curves", "training_convergence.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {plot_path}")
    else:
        print("No data parsed.")
else:
    print(f"Log file {log_path} not found.")
