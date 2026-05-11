import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from PIL import Image
from train import ResNet18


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

        img_path = self.dataset._images[idx]
        trimap_name = os.path.basename(img_path).replace(".jpg", ".png")
        trimap_path = os.path.join(self.trimap_dir, trimap_name)

        trimap = Image.open(trimap_path).convert("L")

        image = self.img_transform(image)
        trimap = self.trimap_transform(trimap)

        trimap = (trimap * 255).round()
        trimap[trimap == 1] = 255
        trimap[trimap == 2] = 0
        trimap[trimap == 3] = 128
        trimap = trimap / 255.0

        combined = torch.cat([image, trimap], dim=0)
        return combined, label


img_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

trimap_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    model = ResNet18(in_channels=4, dropout=0.3)
    model.load_state_dict(torch.load("best_model.pth", map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()

    test_set = PetDatasetWithTrimap("./data", "test", img_transform, trimap_transform)
    test_loader = DataLoader(test_set, batch_size=64, num_workers=0)

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    print(f"Test accuracy: {accuracy:.3f} ({correct}/{total})")
