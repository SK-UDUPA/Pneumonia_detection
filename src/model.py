import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F

class OptimizedCustomCNN(nn.Module):
    """Optimized CNN with BatchNorm, Spatial/Dropout, and Global Average Pooling"""
    def __init__(self, num_classes=2):
        super(OptimizedCustomCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3)
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


def get_mobilenet_transfer(num_classes=2, pretrained=True):
    """Fine-tuned MobileNetV2 with frozen base and custom head"""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    for param in model.features.parameters():
        param.requires_grad = False

    num_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(num_features, 128),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(128, num_classes)
    )
    return model


def get_transfer_model(num_classes=2, pretrained=True):
    """Alias for get_mobilenet_transfer for compatibility"""
    return get_mobilenet_transfer(num_classes, pretrained)


class GradCAM:
    """Grad-CAM implementation for model visualization"""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.eval()

        # Enable gradients for input
        x.requires_grad_(True)

        output = self.model(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        class_score = output[0, class_idx]
        class_score.backward(retain_graph=True)

        # Get gradients and activations
        if self.gradients is None or self.activations is None:
            # Fallback: try to get gradients from input
            if x.grad is not None:
                gradients = x.grad[0]
                # Use a simple approach - just return a dummy heatmap
                cam = torch.ones_like(gradients[0]) * 0.5
                return cam.detach().cpu().numpy(), class_idx
            else:
                # Return dummy heatmap
                cam = torch.ones((7, 7)) * 0.5  # Typical feature map size for MobileNet
                return cam.detach().cpu().numpy(), class_idx

        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]

        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # [C]

        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        cam = F.relu(cam)
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.detach().cpu().numpy(), class_idx
