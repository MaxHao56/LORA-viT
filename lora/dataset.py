# dataset.py
import os, glob, cv2, torch
from torch.utils.data import Dataset
from torchvision import transforms

class ImageDataset(Dataset):
    def __init__(self, path_hr, scale=4, patch_size=128):
        self.hr = sorted(glob.glob(os.path.join(path_hr, "*.png")))
        self.tf = transforms.ToTensor()
        self.scale = scale
        self.patch_size = patch_size

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, idx):
        hr = cv2.imread(self.hr[idx])[:, :, ::-1].copy()
        h, w, _ = hr.shape
        if h < self.patch_size or w < self.patch_size:
            raise ValueError(f"Image too small: {self.hr[idx]}")

        x = torch.randint(0, w - self.patch_size + 1, (1,)).item()
        y = torch.randint(0, h - self.patch_size + 1, (1,)).item()

        hr_patch = hr[y:y+self.patch_size, x:x+self.patch_size]
        lr_patch = cv2.resize(
            hr_patch,
            (self.patch_size//self.scale, self.patch_size//self.scale),
            interpolation=cv2.INTER_CUBIC
        ).copy()

        return self.tf(lr_patch), self.tf(hr_patch)
