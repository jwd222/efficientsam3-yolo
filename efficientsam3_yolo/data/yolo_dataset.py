import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class YOLODataset(Dataset):
    """
    Standard YOLO format dataset loader.
    Expects: images/ + labels/ directories with matching filenames.
    Label format per line: class_id cx cy w h (normalized 0-1).
    """

    def __init__(self, root, img_size=1008, augment=True):
        super().__init__()
        self.root = root
        self.img_size = img_size
        self.augment = augment

        img_dir = os.path.join(root, "images")
        self.image_paths = sorted(
            glob.glob(os.path.join(img_dir, "*.jpg")) +
            glob.glob(os.path.join(img_dir, "*.png"))
        )
        self.label_paths = []
        for img_path in self.image_paths:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            label_path = os.path.join(root, "labels", basename + ".txt")
            self.label_paths.append(label_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img_w, img_h = img.size

        boxes = []
        labels = []
        label_path = self.label_paths[idx]
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    if w < 0.001 or h < 0.001:
                        continue
                    boxes.append([cx, cy, w, h])
                    labels.append(cls_id)

        if self.augment:
            img, boxes, labels = self._augment(img, boxes, labels)

        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = torch.from_numpy(img).permute(2, 0, 1)

        if len(boxes) > 0:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            boxes = torch.zeros(0, 4, dtype=torch.float32)
            labels = torch.zeros(0, dtype=torch.int64)

        return img, boxes, labels

    def _augment(self, img, boxes, labels):
        import random
        if random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if len(boxes) > 0:
                boxes = [[1 - b[0], b[1], b[2], b[3]] for b in boxes]
        return img, boxes, labels

    @staticmethod
    def collate_fn(batch):
        imgs, boxes, labels = [], [], []
        batch_idx = 0
        targets = []
        for img, b, l in batch:
            imgs.append(img)
            if b.size(0) > 0:
                idx = torch.full((b.size(0), 1), batch_idx, dtype=torch.int64)
                cls = l.unsqueeze(1)
                target = torch.cat([idx, cls, b], dim=1)
                targets.append(target)
            batch_idx += 1

        if targets:
            targets = torch.cat(targets, dim=0)
        else:
            targets = torch.zeros(0, 6, dtype=torch.float32)

        return torch.stack(imgs), targets
