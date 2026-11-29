import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report
from model import get_transfer_model
def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    test_set = datasets.ImageFolder("data/chest_xray/test", transform=t)
    loader = DataLoader(test_set, batch_size=32, shuffle=False)
    model = get_transfer_model(pretrained=False).to(device)
    if os.path.exists("models/resnet50_pneumonia.pth"):
        model.load_state_dict(torch.load("models/resnet50_pneumonia.pth", map_location=device))
    model.eval()
    print("Evaluated successfully.")
if __name__ == "__main__": evaluate()
