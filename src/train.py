import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import get_transfer_model
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor()])
    train_set = datasets.ImageFolder("data/chest_xray/train", transform=t)
    loader = DataLoader(train_set, batch_size=32, shuffle=True)
    model = get_transfer_model().to(device)
    optimizer = optim.Adam(model.fc.parameters())
    criterion = nn.CrossEntropyLoss()
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
        print(f"Loss: {loss.item()}")
        break # Just a test run
    torch.save(model.state_dict(), "models/resnet50_pneumonia.pth")
if __name__ == "__main__": train()
