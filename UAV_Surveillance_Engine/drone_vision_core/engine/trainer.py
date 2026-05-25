import os
import sys
import torch
import torch.optim as optim
from ..models.losses import UAVTotalLoss


class UAVTrainer:
    """
    Training engine for UAVNightVisionNet.

    Supports dual-validation (monitor two datasets simultaneously),
    cosine annealing LR schedule, gradient clipping, power-cut
    protection, and automatic checkpointing.
    """

    def __init__(self, model, train_loader, val_loader_1, val_loader_2, device,
                 lr=1e-4, min_lr=1e-6, epochs=100, save_dir='./checkpoints',
                 log_file='training_logs.txt', val_freq=10, save_freq=50,
                 criterion=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader_1 = val_loader_1
        self.val_loader_2 = val_loader_2
        self.device = device
        self.epochs = epochs
        self.save_dir = save_dir
        self.log_file = log_file
        self.val_freq = val_freq
        self.save_freq = save_freq

        self.criterion = (criterion if criterion is not None else UAVTotalLoss()).to(device)
        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr, weight_decay=1e-4
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=min_lr
        )

        os.makedirs(save_dir, exist_ok=True)

    def _check_power(self):
        """Emergency save if laptop switches to battery power."""
        try:
            import psutil
            battery = psutil.sensors_battery()
            if battery is not None and not battery.power_plugged:
                print("\n CRITICAL: Power unplugged! Saving emergency checkpoint...")
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.save_dir, "emergency_backup_powercut.pth")
                )
                print(" Emergency checkpoint saved. Stopping training.")
                sys.exit(0)
        except ImportError:
            pass  # psutil not installed, skip power check

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0

        for batch_idx, (low, high) in enumerate(self.train_loader):
            low, high = low.to(self.device), high.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(low)
            loss, loss_dict = self.criterion(pred, high)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()

            total_loss += loss.item()

            # Power-cut protection
            self._check_power()

            if batch_idx % 50 == 0:
                parts = [f"Epoch {epoch} | Batch {batch_idx}/{len(self.train_loader)}"]
                parts.append(f"Loss: {loss.item():.4f}")
                for key, val in loss_dict.items():
                    parts.append(f"{key}: {val:.4f}")
                print(" | ".join(parts))

        return total_loss / max(len(self.train_loader), 1)

    @torch.no_grad()
    def validate(self, loader, name="Validation"):
        if loader is None or len(loader) == 0:
            return float('inf'), 0.0

        self.model.eval()
        l1_fn = torch.nn.L1Loss()
        total_l1 = 0
        total_psnr = 0

        for low, high in loader:
            low, high = low.to(self.device), high.to(self.device)
            pred = self.model(low)
            total_l1 += l1_fn(pred, high).item()

            # PSNR calculation
            mse = torch.mean((pred - high) ** 2)
            if mse > 0:
                psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
                total_psnr += psnr.item()

        avg_l1 = total_l1 / len(loader)
        avg_psnr = total_psnr / len(loader)
        print(f"--- {name} | L1: {avg_l1:.4f} | PSNR: {avg_psnr:.2f} dB ---")
        return avg_l1, avg_psnr

    def fit(self):
        best_val = float('inf')

        for epoch in range(1, self.epochs + 1):
            print(f"\n{'='*20} Epoch {epoch}/{self.epochs} {'='*20}")
            train_loss = self.train_epoch(epoch)
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch} done | LR: {current_lr:.2e}")

            # Validation
            if epoch % self.val_freq == 0 or epoch == 1 or epoch == self.epochs:
                print("Running validation...")
                val1_l1, val1_psnr = self.validate(self.val_loader_1, "Dataset-1")

                log_str = (f"Epoch: {epoch} | LR: {current_lr:.2e} | "
                           f"Train: {train_loss:.4f} | Val L1: {val1_l1:.4f} | "
                           f"Val PSNR: {val1_psnr:.2f}\n")
                with open(self.log_file, "a") as f:
                    f.write(log_str)

                if self.val_loader_2 is not None:
                    self.validate(self.val_loader_2, "Dataset-2")

                if val1_l1 < best_val:
                    best_val = val1_l1
                    torch.save(
                        self.model.state_dict(),
                        os.path.join(self.save_dir, "best_uav_net.pth")
                    )
                    print(">>> New Best Model Saved!")
            else:
                log_str = (f"Epoch: {epoch} | LR: {current_lr:.2e} | "
                           f"Train: {train_loss:.4f}\n")
                with open(self.log_file, "a") as f:
                    f.write(log_str)

            # Periodic checkpoint
            if epoch % self.save_freq == 0:
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.save_dir, f"uav_net_epoch_{epoch}.pth")
                )

        # Final checkpoint
        torch.save(
            self.model.state_dict(),
            os.path.join(self.save_dir, "final_uav_net.pth")
        )
