import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.datasets import OxfordIIITPet
from PIL import Image
from tqdm import tqdm


# ── ResNet-18 (4-channel input: RGB + trimap) ─────────────

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return self.relu(out)


class ResNet18(nn.Module):
    def __init__(self, in_channels=4, num_classes=37, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, num_classes)

        self._init_weights()

    def _make_layer(self, in_channels, out_channels, num_blocks, stride):
        layers = [BasicBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)


# ── Dataset with trimap ───────────────────────────────────

class PetDatasetWithTrimap(Dataset):
    def __init__(self, root, split, img_transform, trimap_transform):
        self.dataset = OxfordIIITPet(root=root, split=split, download=True)
        self.trimap_dir = os.path.join(root, "oxford-iiit-pet", "annotations", "trimaps")
        self.img_transform = img_transform
        self.trimap_transform = trimap_transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]

        # get matching trimap filename
        img_path = self.dataset._images[idx]
        trimap_name = os.path.basename(img_path).replace(".jpg", ".png")
        trimap_path = os.path.join(self.trimap_dir, trimap_name)

        trimap = Image.open(trimap_path).convert("L")

        # apply spatial transforms with same random seed
        seed = torch.randint(0, 2**32, (1,)).item()

        torch.manual_seed(seed)
        image = self.img_transform(image)

        torch.manual_seed(seed)
        trimap = self.trimap_transform(trimap)

        # ToTensor maps [1,2,3] → [1/255, 2/255, 3/255]
        # recover original values and map: 1(fg)→1.0, 2(bg)→0.0, 3(boundary)→0.5
        trimap = (trimap * 255).round()
        trimap[trimap == 1] = 255  # foreground → 1.0
        trimap[trimap == 2] = 0    # background → 0.0
        trimap[trimap == 3] = 128  # boundary → 0.5
        trimap = trimap / 255.0

        # stack RGB + trimap → 4 channels
        combined = torch.cat([image, trimap], dim=0)
        return combined, label


# ── Transforms ────────────────────────────────────────────

train_img_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_trimap_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=15, translate=(0.1, 0.1)),
    transforms.ToTensor(),
])

val_img_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_trimap_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

# Offline augmentation pool, with a light online rotation applied per fetch so
# the model sees fresh variants of each cached sample every epoch.
class OfflineAugmentedDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        angle = (torch.rand(1).item() - 0.5) * 20  # ±10°
        x = TF.rotate(x, angle, fill=0)
        return x, y


# ── Training ──────────────────────────────────────────────

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Split trainval 80/20 → train + val. Test split stays untouched (per coursework spec).
    trainval_train = PetDatasetWithTrimap("./data", "trainval", train_img_transform, train_trimap_transform)
    trainval_val = PetDatasetWithTrimap("./data", "trainval", val_img_transform, val_trimap_transform)

    base_n = len(trainval_val)
    indices = torch.randperm(base_n).tolist()
    split = int(0.8 * base_n)
    train_indices, val_indices = indices[:split], indices[split:]

    # offline augmentation: pre-generate a fixed augmented training set (3.5× train size),
    # cycling through train indices. Each sample is independently augmented because
    # PetDatasetWithTrimap.__getitem__ draws a fresh seed every call.
    N_AUG = int(3.5 * len(train_indices))
    print(f"Generating offline augmented training set ({N_AUG} samples ≈ 3.5× of {len(train_indices)})...")
    offline_samples = []
    for k in range(N_AUG):
        i = train_indices[k % len(train_indices)]
        offline_samples.append(trainval_train[i])
    print(f"  {len(offline_samples)} augmented training samples ready.")

    train_set = OfflineAugmentedDataset(offline_samples)
    val_set = Subset(trainval_val, val_indices)

    train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=64, num_workers=0)

    model = ResNet18(in_channels=4, dropout=0.3).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

    NUM_EPOCHS = 30
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    best_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        scheduler.step()

        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f} | LR: {scheduler.get_last_lr()[0]:.5f}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print(f"  Saved best model (val acc: {val_acc:.3f})")

    print(f"\nBest validation accuracy: {best_acc:.3f}")
