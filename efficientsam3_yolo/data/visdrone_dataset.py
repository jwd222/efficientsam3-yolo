import os
import glob
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

VISDRONE_CLASS_MAP = {
    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 8, 9: 9, 10: 9, 11: 9,
}


class VisDroneDataset(Dataset):
    """
    VisDrone-DET dataset loader.

    VisDrone annotation format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
    We convert to YOLO format: class_id cx cy w h (normalized).

    Ignores: ignored regions (class 12), crowds (class 11 mapped to motor).
    """

    def __init__(self, root, split="train", img_size=1008, augment=True):
        super().__init__()
        self.root = root
        self.img_size = img_size
        self.augment = augment
        self.split = split

        img_dir = os.path.join(root, split, "images")
        ann_dir = os.path.join(root, split, "annotations")

        self.image_paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        self.annotation_paths = []
        for img_path in self.image_paths:
            basename = os.path.splitext(os.path.basename(img_path))[0]
            ann_path = os.path.join(ann_dir, basename + ".txt")
            self.annotation_paths.append(ann_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img_w, img_h = img.size

        boxes = []
        labels = []
        ann_path = self.annotation_paths[idx]
        if os.path.exists(ann_path):
            with open(ann_path, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    x, y, w, h, score, cls_id = (
                        float(parts[0]), float(parts[1]), float(parts[2]),
                        float(parts[3]), float(parts[4]), int(parts[5]),
                    )
                    if cls_id == 12:
                        continue
                    if w < 2 or h < 2:
                        continue
                    mapped_cls = VISDRONE_CLASS_MAP.get(cls_id, cls_id)
                    cx = (x + w / 2) / img_w
                    cy = (y + h / 2) / img_h
                    nw = w / img_w
                    nh = h / img_h
                    boxes.append([cx, cy, nw, nh])
                    labels.append(mapped_cls)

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
