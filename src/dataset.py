import os
from typing import Tuple, List, Optional
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp'}

def get_default_transforms(img_size: int = 224, augment: bool = False):
    if augment:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(7),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

class FolderBinaryDataset(Dataset):
    """Kaggle Pneumonia dataset layout:
    root/
      train/
        NORMAL/*.jpeg
        PNEUMONIA/*.jpeg
      val/
        NORMAL/*.jpeg
        PNEUMONIA/*.jpeg
      test/
        NORMAL/*.jpeg
        PNEUMONIA/*.jpeg
    """
    CLASSES = ['NORMAL', 'PNEUMONIA']

    def __init__(self, root: str, split: str = 'train', img_size: int = 224, augment: bool = False):
        self.root = os.path.join(root, split)
        self.img_size = img_size
        self.transform = get_default_transforms(img_size, augment)
        self.samples: List[Tuple[str, int]] = []
        for idx, cls in enumerate(self.CLASSES):
            d = os.path.join(self.root, cls)
            if not os.path.isdir(d):
                raise FileNotFoundError(f'Missing directory: {d}')
            for fname in os.listdir(d):
                if os.path.splitext(fname)[1].lower() in IMG_EXTS:
                    self.samples.append((os.path.join(d, fname), idx))

        if not self.samples:
            raise RuntimeError(f'No images found in {self.root}')

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = Image.open(path).convert('RGB')
        img = self.transform(img)
        return img, target, path
