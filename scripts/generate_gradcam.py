import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import torch
import numpy as np
import matplotlib.pyplot as plt
import cv2
from PIL import Image
from torchvision import transforms
from model import get_transfer_model, GradCAM

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = get_transfer_model(pretrained=False).to(device)
model.load_state_dict(torch.load('models/chest_xray_best_model.pth', map_location=device))
model.eval()

# Get target layer for MobileNetV2 (last conv layer)
target_layer = model.features[-1][0]  # Last conv layer

gradcam = GradCAM(model, target_layer)

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Find one normal and one pneumonia image
normal_img_path = None
pneumonia_img_path = None

for fname in os.listdir('data/chest_xray/test/NORMAL'):
    normal_img_path = 'data/chest_xray/test/NORMAL/' + fname
    break

for fname in os.listdir('data/chest_xray/test/PNEUMONIA'):
    pneumonia_img_path = 'data/chest_xray/test/PNEUMONIA/' + fname
    break

print('Normal image:', normal_img_path)
print('Pneumonia image:', pneumonia_img_path)

os.makedirs('outputs/plots/gradcam', exist_ok=True)

def process_and_save(img_path, save_name, target_class=None):
    orig_img = Image.open(img_path).convert('RGB')
    orig_np = np.array(orig_img.resize((224, 224)))

    input_tensor = transform(orig_img).unsqueeze(0).to(device)

    cam, pred_class = gradcam(input_tensor, class_idx=target_class)

    cam_resized = cv2.resize(cam, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_np, 0.6, heatmap, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(orig_np)
    axes[0].set_title('Original (True: ' + os.path.basename(os.path.dirname(img_path)) + ')')
    axes[0].axis('off')

    axes[1].imshow(cam_resized, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')

    axes[2].imshow(overlay)
    pred_label = 'PNEUMONIA' if pred_class == 1 else 'NORMAL'
    axes[2].set_title('Overlay (Pred: ' + pred_label + ')')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig('outputs/plots/gradcam/' + save_name, dpi=150)
    plt.close()
    print('Saved', save_name)

process_and_save(normal_img_path, 'gradcam_normal.png')
process_and_save(pneumonia_img_path, 'gradcam_pneumonia.png')
print('Grad-CAM visualizations saved!')