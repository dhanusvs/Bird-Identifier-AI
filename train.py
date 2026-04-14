import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import os

# 1. Setup Device (Optimized for M4 Pro)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Data Preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(), # Good for bird symmetry
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# Load Datasets
train_dir = 'data/train'
val_dir = 'data/validation'

train_dataset = datasets.ImageFolder(train_dir, transform=transform)
val_dataset = datasets.ImageFolder(val_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# 3. Model Definition
# Using MobileNetV3 Large - excellent balance of speed and accuracy
model = models.mobilenet_v3_large(weights='DEFAULT')

# Freeze the base layers (optional, but speeds up early training)
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer for your 25 bird species
num_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(num_features, 25)
model = model.to(device)

# 4. Loss and Optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier[3].parameters(), lr=0.001)

# 5. Training Loop
num_epochs = 15
print("Starting Training...")

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    # Validation phase
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {running_loss/len(train_loader):.4f} - Val Acc: {100 * correct / total:.2f}%")

# 6. Save the Model
torch.save(model.state_dict(), 'models/bird_model.pth')
# Save the class names to a text file for the app to read
with open('models/classes.txt', 'w') as f:
    for cls in train_dataset.classes:
        f.write(f"{cls}\n")
print("Model saved to models/bird_model.pth")