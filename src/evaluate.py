import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import get_transfer_model

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_set = datasets.ImageFolder("data/chest_xray/test", transform=transform)
    loader = DataLoader(test_set, batch_size=16, shuffle=False, num_workers=0)

    model = get_transfer_model(pretrained=False).to(device)

    model_path = "models/chest_xray_best_model.pth"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}")
        return

    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # Classification report
    target_names = test_set.classes
    report = classification_report(all_labels, all_preds, target_names=target_names, output_dict=True)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    print("\nConfusion Matrix:")
    print(cm)

    # Plot confusion matrix
    os.makedirs("outputs/plots", exist_ok=True)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Chest X-Ray Pneumonia Detection')
    plt.tight_layout()
    plt.savefig("outputs/plots/confusion_matrix.png", dpi=150)
    plt.close()
    print("\nConfusion matrix saved to outputs/plots/confusion_matrix.png")

    # Save detailed report
    import json
    with open("outputs/evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("Detailed report saved to outputs/evaluation_report.json")

    # Accuracy
    accuracy = report['accuracy']
    print(f"\nFinal Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

    return report

if __name__ == "__main__": evaluate()
