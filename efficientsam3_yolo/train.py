import os
import sys
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from efficientsam3_yolo.config import load_config
from efficientsam3_yolo.detector.model import EfficientSAM3YOLO
from efficientsam3_yolo.detector.losses import DetectionLoss
from efficientsam3_yolo.data.visdrone_dataset import VisDroneDataset
from efficientsam3_yolo.data.yolo_dataset import YOLODataset
from efficientsam3_yolo.utils.metrics import evaluate_detections


def safe_torch_load(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    return ckpt


def build_optimizer(model, config, phase=1):
    train_cfg = config["training"]
    weight_decay = train_cfg["weight_decay"]

    if phase == 2:
        backbone_lr_ratio = train_cfg.get("phase2_backbone_lr_ratio", 0.1)
        param_groups = model.get_param_groups(
            lr=train_cfg["lr"],
            backbone_lr_ratio=backbone_lr_ratio,
            weight_decay=weight_decay,
        )
    else:
        params = model.get_trainable_params()
        param_groups = [{"params": params}]

    if train_cfg["optimizer"] == "adamw":
        return torch.optim.AdamW(param_groups, lr=train_cfg["lr"], weight_decay=weight_decay)
    elif train_cfg["optimizer"] == "sgd":
        return torch.optim.SGD(param_groups, lr=train_cfg["lr"], momentum=0.937, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {train_cfg['optimizer']}")


def build_scheduler(optimizer, config, epochs, lr):
    cfg = config["training"]
    if cfg["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)
    return None


def build_dataloader(config, split="train", batch_size=None):
    data_cfg = config["data"]
    train_cfg = config["training"]
    img_size = config["model"]["input_size"][0]

    if "visdrone" in data_cfg and os.path.exists(data_cfg["visdrone"]["root"]):
        augment = split == "train"
        dataset = VisDroneDataset(
            root=data_cfg["visdrone"]["root"],
            split=split if split == "train" else data_cfg["visdrone"]["val_split"],
            img_size=img_size,
            augment=augment,
        )
    elif split == "train" and "custom" in data_cfg and os.path.exists(data_cfg["custom"]["train"]):
        dataset = YOLODataset(root=data_cfg["custom"]["train"], img_size=img_size, augment=True)
    elif split == "val" and "custom" in data_cfg and os.path.exists(data_cfg["custom"]["val"]):
        dataset = YOLODataset(root=data_cfg["custom"]["val"], img_size=img_size, augment=False)
    else:
        raise FileNotFoundError(f"No dataset found for split '{split}'")

    num_workers = train_cfg.get("num_workers", 4)
    if batch_size is None:
        batch_size = train_cfg["batch_size"]
    shuffle = split == "train"

    collate_fn = dataset.collate_fn
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                     pin_memory=True, collate_fn=collate_fn, drop_last=split == "train",
                     persistent_workers=True, prefetch_factor=2)


def train_one_epoch(model, loader, loss_fn, optimizer, scaler, device, epoch, config, grad_clip=10.0):
    model.train()
    if hasattr(model.backbone, 'unfreeze') and not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()

    total_loss = 0.0
    cls_loss_sum = 0.0
    box_loss_sum = 0.0
    dfl_loss_sum = 0.0
    num_batches = 0

    for batch_idx, (imgs, targets) in enumerate(loader):
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        if config["training"].get("amp", False) and device.type == "cuda":
            with autocast(device_type="cuda", dtype=torch.bfloat16):
                predictions = model(imgs)
                loss, loss_items = loss_fn(predictions, targets, img_size=config["model"]["input_size"][0])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            predictions = model(imgs)
            loss, loss_items = loss_fn(predictions, targets, img_size=config["model"]["input_size"][0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        cls_loss_sum += loss_items["cls"].item()
        box_loss_sum += loss_items["box"].item()
        dfl_loss_sum += loss_items["dfl"].item()
        num_batches += 1

        if batch_idx % 50 == 0:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"  Epoch [{epoch}] Batch [{batch_idx}/{len(loader)}] "
                f"loss={loss.item():.4f} cls={loss_items['cls'].item():.4f} "
                f"box={loss_items['box'].item():.4f} dfl={loss_items['dfl'].item():.4f} lr={lr:.6f}"
            )

    return {
        "total": total_loss / max(num_batches, 1),
        "cls": cls_loss_sum / max(num_batches, 1),
        "box": box_loss_sum / max(num_batches, 1),
        "dfl": dfl_loss_sum / max(num_batches, 1),
    }


@torch.no_grad()
def validate(model, loader, device, config):
    model.eval()
    all_predictions = []
    all_targets = []
    num_classes = config["model"]["head"]["num_classes"]

    for imgs, targets in loader:
        imgs = imgs.to(device)
        img_shape = (config["model"]["input_size"][0], config["model"]["input_size"][1])

        batch_dets = model.predict(imgs, img_shape=img_shape)
        all_predictions.extend(batch_dets)

        batch_size = imgs.size(0)
        for i in range(batch_size):
            img_targets = targets[targets[:, 0] == i]
            img_gt = []
            if img_targets.size(0) > 0:
                for t in img_targets:
                    cx, cy, w, h = t[2], t[3], t[4], t[5]
                    img_size = config["model"]["input_size"][0]
                    x1 = (cx - w / 2) * img_size
                    y1 = (cy - h / 2) * img_size
                    x2 = (cx + w / 2) * img_size
                    y2 = (cy + h / 2) * img_size
                    img_gt.append({"bbox": [x1.item(), y1.item(), x2.item(), y2.item()],
                                   "class_id": int(t[1])})
            all_targets.append(img_gt)

    total_dets = sum(len(p) for p in all_predictions)
    total_gt = sum(len(t) for t in all_targets)
    if total_dets > 0:
        all_scores = [d["score"] for img_dets in all_predictions for d in img_dets]
        avg_conf = sum(all_scores) / len(all_scores)
        max_conf = max(all_scores)
        print(f"  [Diag] dets={total_dets} gt={total_gt} avg_conf={avg_conf:.4f} max_conf={max_conf:.4f}")
    else:
        print(f"  [Diag] dets=0 gt={total_gt} -- no detections above conf_threshold")

    mAP, _ = evaluate_detections(all_predictions, all_targets, num_classes, iou_threshold=0.5)
    return mAP


def train(config_path=None, phase=1, resume=None, output_dir="runs/yolo_train"):
    config = load_config(config_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = EfficientSAM3YOLO.from_config(config)
    model.to(device)

    if phase == 2:
        model.unfreeze_backbone()
        backbone_count = sum(1 for p in model.backbone.parameters() if p.requires_grad)
        head_count = sum(1 for p in model.parameters() if p.requires_grad) - backbone_count
        print(f"Phase 2: unfroze backbone ({backbone_count} params), head ({head_count} params)")

    head_cfg = config["model"]["head"]
    loss_fn = DetectionLoss(
        num_classes=head_cfg["num_classes"],
        reg_max=head_cfg["reg_max"],
        strides=head_cfg["strides"],
    ).to(device)

    train_cfg = config["training"]
    if phase == 1:
        epochs = train_cfg["epochs"]
        lr = train_cfg["lr"]
    else:
        epochs = train_cfg.get("phase2_epochs", 50)
        lr = train_cfg.get("phase2_lr", 0.0001)

    optimizer = build_optimizer(model, config, phase=phase)
    if phase == 2:
        backbone_lr_ratio = train_cfg.get("phase2_backbone_lr_ratio", 0.1)
        for pg in optimizer.param_groups:
            if pg.get("name") == "head":
                pg["lr"] = lr
            elif pg.get("name") == "backbone":
                pg["lr"] = lr * backbone_lr_ratio
            else:
                pg["lr"] = lr

    scheduler = build_scheduler(optimizer, config, epochs, lr)
    scaler = GradScaler(enabled=train_cfg.get("amp", False) and device.type == "cuda")

    if phase == 2:
        phase2_bs = train_cfg.get("phase2_batch_size", train_cfg["batch_size"])
        train_loader = build_dataloader(config, split="train", batch_size=phase2_bs)
    else:
        train_loader = build_dataloader(config, split="train")
    val_loader = build_dataloader(config, split="val")

    os.makedirs(output_dir, exist_ok=True)

    best_map = 0.0
    save_freq = train_cfg.get("save_freq", 10)

    eff_bs = phase2_bs if phase == 2 else train_cfg["batch_size"]
    print(f"Phase {phase}: {epochs} epochs, lr={lr:.6f}, bs={eff_bs}")
    if phase == 2:
        backbone_lr_ratio = train_cfg.get("phase2_backbone_lr_ratio", 0.1)
        print(f"  Backbone LR: {lr * backbone_lr_ratio:.6f}, Head LR: {lr:.6f}")
    print(f"Train dataset: {len(train_loader.dataset)} images")
    print(f"Val dataset: {len(val_loader.dataset)} images")

    start_epoch = 0
    if resume and os.path.exists(resume):
        ckpt = safe_torch_load(resume, map_location=device)
        model.load_state_dict(ckpt["model"], strict=False)
        if phase == 1:
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "epoch" in ckpt:
                start_epoch = ckpt["epoch"] + 1
        if "best_map" in ckpt:
            best_map = ckpt["best_map"]
        print(f"Resumed from epoch {start_epoch}, best mAP={best_map:.4f}")

    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch}/{epochs - 1}")
        t0 = time.time()

        loss_dict = train_one_epoch(model, train_loader, loss_fn, optimizer, scaler, device, epoch, config,
                                    grad_clip=train_cfg.get("grad_clip", 10.0))

        dt = time.time() - t0
        print(f"  Train loss: {loss_dict['total']:.4f} (cls={loss_dict['cls']:.4f} box={loss_dict['box']:.4f} "
              f"dfl={loss_dict['dfl']:.4f}) [{dt:.1f}s]")

        if scheduler is not None:
            scheduler.step()

        if (epoch + 1) % 2 == 0:
            mAP = validate(model, val_loader, device, config)
            print(f"  Val mAP@0.5: {mAP:.4f}")

        if (epoch + 1) % save_freq == 0 or (epoch + 1) == epochs:
            mAP = validate(model, val_loader, device, config)
            print(f"  Val mAP@0.5: {mAP:.4f}")

            is_best = mAP > best_map
            if is_best:
                best_map = mAP

            save_path = os.path.join(output_dir, f"epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_map": best_map,
                "config": config,
            }, save_path)

            if is_best:
                best_path = os.path.join(output_dir, "best.pt")
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "best_map": best_map,
                    "config": config,
                }, best_path)
                print(f"  Saved best model (mAP={best_map:.4f})")

    print(f"\nTraining complete. Best mAP@0.5: {best_map:.4f}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Train EfficientSAM3-YOLO")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2], help="Training phase")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    parser.add_argument("--output", type=str, default="runs/yolo_train", help="Output directory")
    args = parser.parse_args()

    train(config_path=args.config, phase=args.phase, resume=args.resume, output_dir=args.output)


if __name__ == "__main__":
    main()
