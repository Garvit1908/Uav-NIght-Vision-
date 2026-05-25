# UAV_Surveillance_Engine | Specialized Aerial Low-Light Enhancement.
"""
UAV_Surveillance - Low-Light Image Enhancement Gradio Demo
Supports AWGN channel degradation simulation (V10).
"""

import os
import sys
import glob
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image
from ultralytics import YOLO
from collections import Counter

# ── Locate the best checkpoint automatically ────────────────────────────
EXPERIMENT_DIR_V11 = os.path.join(os.path.dirname(__file__), "experiments", "uav_v11_perceptual")
EXPERIMENT_DIR_V10 = os.path.join(os.path.dirname(__file__), "experiments", "uav_v10_awgn")
EXPERIMENT_DIR_V9 = os.path.join(os.path.dirname(__file__), "experiments", "uav_v9_mixed")

def find_best_checkpoint(exp_dir: str) -> str:
    best_path = os.path.join(exp_dir, "best_uav_net.pth")
    if os.path.exists(best_path):
        return best_path
    
    checkpoints = glob.glob(os.path.join(exp_dir, "uav_net_epoch_*.pth"))
    if not checkpoints:
        return ""
    checkpoints.sort(key=lambda x: int(os.path.basename(x).split('_')[3].split('.')[0]), reverse=True)
    return checkpoints[0]


# ── Load model ──────────────────────────────────────────────────────────
print("Loading UAV_Surveillance model...")

from drone_vision_core import UAVNightVisionNet
from drone_vision_core.data.awgn import AWGNSimulator

# Try V11 first (dim=96, blocks=8), then V9 (dim=64, blocks=6)
weights_path = find_best_checkpoint(EXPERIMENT_DIR_V11)
if weights_path:
    model_version = "V11-Perceptual"
    model = UAVNightVisionNet(in_channels=3, dim=96, num_blocks=8)
else:
    weights_path = find_best_checkpoint(EXPERIMENT_DIR_V9)
    model_version = "V9-Mixed"
    model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)
    if not weights_path:
        weights_path = find_best_checkpoint(EXPERIMENT_DIR_V10)
        model_version = "V10-AWGN"

print(f"Using checkpoint: {weights_path} ({model_version})")

if os.path.exists(weights_path):
    try:
        checkpoint = torch.load(weights_path, map_location='cpu')
        model.load_state_dict(checkpoint)
    except Exception as e:
        print(f"Could not load checkpoint. Error: {e}")
else:
    print("Warning: No trained weights found. Please run training first.")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
model.eval()
print(f"Model loaded on {device}")

# AWGN simulator for demo
awgn_sim = AWGNSimulator()

# ── Load YOLOv8 (with timeout) ──────────────────────────────────────────
print("Loading YOLOv8 model...")
import os
import threading
os.environ["YOLO_VERBOSE"] = "False"
try:
    from ultralytics import settings
    settings.update({'sync': False, 'analytics': False})
except Exception:
    pass

yolo_model = None
def _load_yolo():
    global yolo_model
    try:
        yolo_model = YOLO('yolov8n.pt')
    except Exception as e:
        print(f"YOLO load failed: {e}")

_yolo_thread = threading.Thread(target=_load_yolo, daemon=True)
_yolo_thread.start()
_yolo_thread.join(timeout=30)
if yolo_model is None:
    print("WARNING: YOLOv8 did not load in 30s. Detection disabled.")
else:
    print("YOLOv8 loaded.")

def enhance_image(input_image: np.ndarray, enable_awgn: bool = False,
                  noise_sigma: float = 25.0):
  if input_image is None:
    return None, None, "### Detection Counts\n_No input image._"

  # Gradio provides RGB, and the model was trained on RGB
  input_rgb = input_image.astype(np.float32) / 255.0
  input_tensor = (torch.from_numpy(input_rgb.copy())
          .permute(2, 0, 1).unsqueeze(0).to(device))

  # ── Optionally add AWGN channel noise ──────────────────────────────
  if enable_awgn and noise_sigma > 0:
      sigma_norm = noise_sigma / 255.0
      noise = torch.randn_like(input_tensor) * sigma_norm
      noisy_tensor = torch.clamp(input_tensor + noise, 0.0, 1.0)
  else:
      noisy_tensor = input_tensor

  # Create noisy preview for display
  noisy_preview = noisy_tensor[0].permute(1, 2, 0).cpu().numpy()
  noisy_preview = (noisy_preview * 255).astype(np.uint8)

  # ── Pad to multiple of 4 ──────────────────────────────────────────
  factor = 4
  _, _, h, w = noisy_tensor.shape
  H = ((h + factor - 1) // factor) * factor
  W = ((w + factor - 1) // factor) * factor
  input_padded = F.pad(noisy_tensor, (0, W-w, 0, H-h), mode='reflect')

  with torch.no_grad():
    output_padded = model(input_padded)

  output = output_padded[:, :, :h, :w].clamp(0, 1)
  out_np = output[0].permute(1, 2, 0).cpu().numpy()  # float32 [0,1]
  
  out_rgb = (out_np * 255).astype(np.uint8)

  # --- Post-processing (noise-aware pipeline) ---
  if model_version == "V10-AWGN":
      # V10 pipeline: prioritize noise suppression over sharpness
      # Step 1: Strong bilateral filter (edge-preserving denoising)
      out_rgb = cv2.bilateralFilter(out_rgb, d=9, sigmaColor=75, sigmaSpace=75)
      # Step 2: Additional NLM denoising for remaining grain
      out_rgb = cv2.fastNlMeansDenoisingColored(out_rgb, None, 6, 6, 7, 21)
      # Step 3: Gentle saturation boost (10% — less aggressive to avoid color noise)
      hsv = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2HSV).astype("float32")
      h_ch, s_ch, v_ch = cv2.split(hsv)
      s_ch = np.clip(s_ch * 1.1, 0, 255)
      hsv = cv2.merge([h_ch, s_ch, v_ch])
      out_rgb = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2RGB)
      # NO sharpening for V10 — it amplifies residual noise
  else:
      # V9 pipeline: standard enhancement for clean inputs
      out_rgb = cv2.fastNlMeansDenoisingColored(out_rgb, None, 3, 3, 7, 21)
      # Saturation Boost (20%)
      hsv = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2HSV).astype("float32")
      h_ch, s_ch, v_ch = cv2.split(hsv)
      s_ch = np.clip(s_ch * 1.2, 0, 255)
      hsv = cv2.merge([h_ch, s_ch, v_ch])
      out_rgb = cv2.cvtColor(hsv.astype("uint8"), cv2.COLOR_HSV2RGB)
      # Smart Sharpening (only for V9)
      blur = cv2.GaussianBlur(out_rgb, (0, 0), sigmaX=1.2)
      out_rgb = cv2.addWeighted(out_rgb, 2.0, blur, -1.0, 0)

  out_rgb = np.ascontiguousarray(out_rgb)

  # ── YOLOv8 Detection ──────────────────────────────────────────────
  if yolo_model is not None:
      results = yolo_model(out_rgb, conf=0.40, classes=[0])
      annotated_rgb = results[0].plot()

      class_indices = results[0].boxes.cls.cpu().numpy().astype(int)
      counts = Counter([yolo_model.names[i] for i in class_indices])

      if counts:
        counts_str = "\n".join([f"- **{cls_name.capitalize()}**: {count}" for cls_name, count in counts.items()])
        mode_str = f"AWGN sigma={noise_sigma:.0f}" if enable_awgn else "Clean"
        counts_str = f"### Detection Counts ({mode_str} | {model_version})\n{counts_str}"
      else:
        counts_str = "### Detection Counts\n_No objects detected._"
  else:
      annotated_rgb = out_rgb
      counts_str = "### Detection Counts\n_YOLOv8 not loaded. Detection disabled._"

  return noisy_preview, annotated_rgb, counts_str


# ── Gradio Interface ────────────────────────────────────────────────────
css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

* { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important; }

.gradiot-container { 
  max-width: 1200px !important; 
  padding: 48px 24px !important;
  background: radial-gradient(circle at 50% 50%, rgba(20, 20, 20, 0.95), rgba(10, 10, 10, 1)) !important;
}

body { 
  background: #0A0A0A !important; 
  min-height: 100vh !important; 
}

.dark { 
  background: #0A0A0A !important; 
}

footer, .footer, #component-0 > footer, .svelte-1ayheos { 
  display: none !important; 
}

/* Glassmorphism Container Effect */
.gradio-block { 
  background: rgba(30, 30, 30, 0.5) !important; 
  backdrop-filter: blur(10px) !important;
  border: 1px solid rgba(255, 255, 255, 0.06) !important;
  border-radius: 16px !important;
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 1px 1px rgba(255, 255, 255, 0.1) !important;
}

/* Luxury Blue Button - Nothing Phone Style */
.gr-button-primary { 
  background: #007AFF !important; 
  border: none !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  font-size: 15px !important;
  padding: 14px 32px !important;
  letter-spacing: 0.3px !important;
  box-shadow: 0 0 20px rgba(0, 122, 255, 0.25), 0 4px 16px rgba(0, 122, 255, 0.15) !important;
  transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1) !important;
}

.gr-button-primary:hover { 
  background: #0066DD !important;
  box-shadow: 0 0 30px rgba(0, 122, 255, 0.4), 0 6px 24px rgba(0, 122, 255, 0.25) !important;
  transform: translateY(-1px) !important;
}

.gr-button-primary:active {
  transform: translateY(0) !important;
}

/* Input Fields */
.gr-input, .gr-textbox { 
  background: rgba(50, 50, 50, 0.4) !important; 
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  border-radius: 12px !important;
  color: #E0E0E0 !important;
  backdrop-filter: blur(8px) !important;
}

.gr-input:focus, .gr-textbox:focus {
  border: 1px solid rgba(0, 122, 255, 0.3) !important;
  box-shadow: 0 0 12px rgba(0, 122, 255, 0.15) !important;
}

/* Labels */
.gr-label { 
  color: #E8E8E8 !important; 
  font-weight: 600 !important;
  font-size: 13px !important;
  margin-bottom: 10px !important;
  letter-spacing: 0.2px !important;
  text-transform: uppercase;
  opacity: 0.95 !important;
}

/* Markdown Text */
.gr-markdown { 
  color: #D0D0D0 !important; 
  font-size: 15px !important;
  line-height: 1.6 !important;
}

.gr-markdown h1, .gr-markdown h2 { 
  color: #FFFFFF !important; 
  font-weight: 700 !important;
  margin-bottom: 28px !important;
  letter-spacing: 0.5px !important;
}

/* Image Containers */
.gr-image { 
  border-radius: 14px !important; 
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  box-shadow: inset 0 1px 2px rgba(0, 0, 0, 0.2) !important;
}

/* Box Container */
.gr-box { 
  background: rgba(28, 28, 28, 0.6) !important;
  border: 1px solid rgba(255, 255, 255, 0.06) !important;
  border-radius: 14px !important;
  padding: 24px !important;
  backdrop-filter: blur(10px) !important;
  box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2), inset 0 1px 1px rgba(255, 255, 255, 0.05) !important;
}

/* Spacing */
.gr-row { gap: 24px !important; }
.gr-column { gap: 18px !important; }

/* Example Thumbnails - Luxury Hover Effect */
.gr-examples-set {
  display: grid !important;
  grid-template-columns: repeat(auto-fit, minmax(80px, 1fr)) !important;
  gap: 12px !important;
}

.gr-examples-set img {
  border-radius: 12px !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  aspect-ratio: 1 !important;
  object-fit: cover !important;
  transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
}

.gr-examples-set img:hover {
  transform: scale(1.06) !important;
  box-shadow: 0 8px 24px rgba(0, 122, 255, 0.2), 0 0 20px rgba(0, 122, 255, 0.1) !important;
  border: 1px solid rgba(0, 122, 255, 0.2) !important;
}

/* Thin Icon Styling */
.gr-icon {
  stroke-width: 1.5 !important;
  opacity: 0.8 !important;
}

/* Upload Area */
.upload-area {
  border: 1px dashed rgba(255, 255, 255, 0.12) !important;
  border-radius: 14px !important;
  backdrop-filter: blur(8px) !important;
}

/* Subtle glow effect on focus */
*:focus-visible {
  outline: none !important;
  box-shadow: 0 0 0 2px #007AFF33 !important;
}
"""

with gr.Blocks(title="UAV_Surveillance - Low-Light Enhancement") as demo:
    gr.Markdown(
        f"""
        # 🌙 Object Detection Under Low-Light Conditions for Surveillance
        **Model: {model_version}** {'| 📡 AWGN Channel Simulation Ready' if model_version == 'V10-AWGN' else ''}
        """
    )

    with gr.Row():
        with gr.Column():
            input_img = gr.Image(
                label="🔦 Low-Light Input",
                type="numpy")
            
            with gr.Accordion("📡 Wireless Channel Simulation (AWGN)", open=False):
                enable_awgn = gr.Checkbox(
                    label="Simulate Channel Degradation",
                    value=False,
                    info="Add AWGN noise to simulate wireless transmission"
                )
                noise_sigma = gr.Slider(
                    minimum=0, maximum=75, value=25, step=1,
                    label="σ (Channel Noise Level)",
                    info="Higher = worse channel quality. Range [15-50] matches training."
                )
            
            enhance_btn = gr.Button("✨ Enhance & Detect", variant="primary", size="lg")

        with gr.Column():
            noisy_preview = gr.Image(
                label="📡 After Channel (Noisy Input)",
                type="numpy",
                interactive=False)
            output_img = gr.Image(
                label="☀️ Enhanced Output (with Detections)",
                type="numpy",
                interactive=False)
            counts_text = gr.Markdown("### Detection Counts\n_No detections yet._")

    enhance_btn.click(
        fn=enhance_image,
        inputs=[input_img, enable_awgn, noise_sigma],
        outputs=[noisy_preview, output_img, counts_text]
    )

    # Example images from the test set
    example_dir = os.path.join(os.path.dirname(__file__), "data", "LOLv1", "Test", "input")
    if os.path.exists(example_dir):
        example_images = sorted(glob.glob(os.path.join(example_dir, "*.png")))[:5]
        if example_images:
            gr.Examples(
                examples=[[img] for img in example_images],
                inputs=[input_img],
                outputs=[noisy_preview, output_img, counts_text],
                fn=enhance_image,
                cache_examples=False,
            )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7865, share=False, css=css)
34