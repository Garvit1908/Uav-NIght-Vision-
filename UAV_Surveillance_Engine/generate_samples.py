# UAV_Surveillance_Engine | Specialized Aerial Low-Light Enhancement.
import os
import glob
import cv2
import torch
import numpy as np
from drone_vision_core.models.uav_net import UAVNightVisionNet
from tqdm import tqdm


def calculate_psnr(img1, img2):
    """Simple PSNR calculation."""
    mse = np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))


def load_model(checkpoint_path=None):
    """Load the UAVNightVisionNet model."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("Warning: No checkpoint found. Using randomly initialized model.")
    
    model.to(device).eval()
    return model, device


def enhance_image(model, device, img_rgb):
    """Enhance a single image using the model."""
    height, width = img_rgb.shape[:2]
    tensor = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
    
    output = output[:, :, :height, :width].clamp(0, 1)
    enhanced = output.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
    return (enhanced * 255.0 + 0.5).astype(np.uint8)

def histogram_equalization(img_rgb):
    # Convert to YUV to equalize only the luminance channel
    img_yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
    img_yuv[:,:,0] = cv2.equalizeHist(img_yuv[:,:,0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

def apply_clahe(img_rgb):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_yuv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV)
    img_yuv[:,:,0] = clahe.apply(img_yuv[:,:,0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)

def main():
    input_dir = os.path.join('data', 'LOLv1', 'Test', 'input')
    target_dir = os.path.join('data', 'LOLv1', 'Test', 'target')
    output_dir = 'project_results'
    checkpoint_path = os.path.join('experiments', 'uav_v6_clean', 'best_uav_net.pth')
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    model, device = load_model(checkpoint_path)

    input_images = sorted(glob.glob(os.path.join(input_dir, '*.png')))[:5]
    
    psnr_scores = {
        'UAVNightVisionNet': [],
        'Hist-Equalization': [],
        'CLAHE': []
    }

    print("\n" + "="*50)
    print("RUNNING COMPARISON ON 5 IMAGES")
    print("="*50)

    for img_path in tqdm(input_images, desc="Processing images"):
        img_name = os.path.basename(img_path)
        gt_path = os.path.join(target_dir, img_name)

        # Read images
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        gt_bgr = cv2.imread(gt_path)
        gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

        # 1. UAVNightVisionNet
        enhanced_retinex = enhance_image(model, device, img_rgb)
        
        # 2. Histogram Equalization
        enhanced_hist = histogram_equalization(img_rgb)
        
        # 3. CLAHE
        enhanced_clahe = apply_clahe(img_rgb)

        # Calculate PSNR
        psnr_retinex = calculate_psnr(enhanced_retinex, gt_rgb)
        psnr_hist = calculate_psnr(enhanced_hist, gt_rgb)
        psnr_clahe = calculate_psnr(enhanced_clahe, gt_rgb)

        psnr_scores['UAVNightVisionNet'].append(psnr_retinex)
        psnr_scores['Hist-Equalization'].append(psnr_hist)
        psnr_scores['CLAHE'].append(psnr_clahe)

        # Save Side-by-Side (Input vs Our Model) for Task 3
        # Convert back to BGR for saving
        retinex_bgr = cv2.cvtColor(enhanced_retinex, cv2.COLOR_RGB2BGR)
        comparison = np.concatenate((img_bgr, retinex_bgr), axis=1)
        
        # Add labels "Input" and "Enhanced (22.36dB)"
        h, w, _ = comparison.shape
        # Create a small header bar
        header = np.zeros((40, w, 3), dtype=np.uint8)
        cv2.putText(header, "ORIGINAL INPUT", (w//4 - 60, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(header, f"UAVNightVisionNet (PSNR: {psnr_retinex:.2f})", (3*w//4 - 140, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        final_img = np.concatenate((header, comparison), axis=0)
        
        out_path = os.path.join(output_dir, f'result_{img_name}')
        cv2.imwrite(out_path, final_img)

    # Print PSNR Table for Task 4
    print("\n" + "="*50)
    print(f"{'Method':<20} | {'Average PSNR (dB)':<20}")
    print("-" * 50)
    for method, scores in psnr_scores.items():
        avg_psnr = np.mean(scores)
        print(f"{method:<20} | {avg_psnr:<20.4f}")
    print("="*50)
    print(f"Results saved in: {output_dir}")

if __name__ == '__main__':
    main()
    