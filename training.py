import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision import models
from torch.utils.data import DataLoader

# =====================================
# Device Configuration
# =====================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print(f"\nUsing Device : {device}")

# =====================================
# Training Transform
# =====================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# Testing Transform
# =====================================

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =====================================
# Load Dataset
# =====================================

train_dataset = ImageFolder(
    root="/Users/vrohitha/Desktop/neuronnetworks/CNN/Project-4_Industrial_Defect_Classification 2/dataset/train_data",
    transform=train_transform
)

test_dataset = ImageFolder(
    root="/Users/vrohitha/Desktop/neuronnetworks/CNN/Project-4_Industrial_Defect_Classification 2/dataset/test_data",
    transform=test_transform
)

# =====================================
# DataLoader
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# =====================================
# Dataset Information
# =====================================

print("\n========== DATASET ==========")
print("Classes :", train_dataset.classes)
print("Class Mapping :", train_dataset.class_to_idx)

print("Training Images :", len(train_dataset))
print("Testing Images  :", len(test_dataset))

images, labels = next(iter(train_loader))

print("Image Batch Shape :", images.shape)
print("Label Batch Shape :", labels.shape)

# =====================================
# Load Pretrained ResNet50
# =====================================

model = models.resnet50(weights="DEFAULT")

# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False

# Replace classifier
num_classes = len(train_dataset.classes)

model.fc = nn.Linear(2048, num_classes)

model = model.to(device)

print("\nResNet50 Loaded Successfully!")

# =====================================
# Loss & Optimizer
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

# =====================================
# Training
# =====================================

num_epochs = 10

print("\n========== TRAINING ==========\n")

for epoch in range(num_epochs):

    model.train()

    running_loss = 0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{num_epochs}] | "
        f"Loss : {epoch_loss:.4f} | "
        f"Accuracy : {epoch_accuracy:.2f}%"
    )

print("\nTraining Completed Successfully!")

# =====================================
# Evaluation
# =====================================

model.eval()

test_loss = 0
correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        test_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (predicted == labels).sum().item()

test_loss /= len(test_loader)

test_accuracy = 100 * correct / total

print("\n========== TEST RESULTS ==========")
print(f"Test Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy:.2f}%")

# =====================================
# Save Model
# =====================================

model_path = "/Users/vrohitha/Desktop/neuronnetworks/CNN/Project-4_Industrial_Defect_Classification 2/Industrial_Defect_ResNet50.pth"

torch.save(model.state_dict(), model_path)

print("\n========== MODEL SAVED ==========")
print(f"Saved as : {model_path}")