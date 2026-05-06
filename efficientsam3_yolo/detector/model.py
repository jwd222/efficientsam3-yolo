import torch
import torch.nn as nn

from .fpn import PANFPN
from .yolo_head import YOLODetectionHead
from .postprocess import DetectionPostprocessor
from ..backbone.efficientvit_extractor import EfficientViTFeatureExtractor


class EfficientSAM3YOLO(nn.Module):
    """
    Full detection model: EfficientViT-B2 + PAN-FPN + YOLO Head.

    Usage:
        model = EfficientSAM3YOLO.from_checkpoint(
            checkpoint_path="efficient_sam3_efficientvit_l_sa_1b_1p.pt",
            num_classes=10,
        )
        detections = model.predict(image_tensor)
    """

    def __init__(self, backbone, fpn, head, postprocessor=None):
        super().__init__()
        self.backbone = backbone
        self.fpn = fpn
        self.head = head
        self.postprocessor = postprocessor
        self.strides = [8, 16, 32]

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path,
        num_classes=10,
        fpn_channels=256,
        reg_max=16,
        freeze_backbone=True,
        conf_threshold=0.25,
        iou_threshold=0.45,
        max_detections=300,
        input_size=(1008, 1008),
    ):
        backbone = EfficientViTFeatureExtractor(
            checkpoint_path=checkpoint_path,
            freeze=freeze_backbone,
        )
        fpn = PANFPN(
            in_channels_list=backbone.get_stage_channels(),
            out_channels=fpn_channels,
        )
        head = YOLODetectionHead(
            num_classes=num_classes,
            fpn_channels=fpn_channels,
            reg_max=reg_max,
        )
        postprocessor = DetectionPostprocessor(
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            reg_max=reg_max,
            input_size=input_size,
        )
        return cls(backbone, fpn, head, postprocessor)

    @classmethod
    def from_config(cls, config):
        model_cfg = config["model"]
        return cls.from_checkpoint(
            checkpoint_path=model_cfg["checkpoint"],
            num_classes=model_cfg["head"]["num_classes"],
            fpn_channels=model_cfg["fpn"]["out_channels"],
            reg_max=model_cfg["head"]["reg_max"],
            freeze_backbone=model_cfg.get("freeze_backbone", True),
            conf_threshold=model_cfg["postprocess"]["conf_threshold"],
            iou_threshold=model_cfg["postprocess"]["iou_threshold"],
            max_detections=model_cfg["postprocess"]["max_detections"],
            input_size=tuple(model_cfg["input_size"]),
        )

    def forward(self, x):
        """
        Training forward: returns raw predictions for loss computation.
        """
        features = self.backbone(x)
        fpn_out = self.fpn([features["p3"], features["p4"], features["p5"]])
        predictions = self.head(fpn_out)
        return predictions

    def predict(self, x, img_shape=None):
        """
        Inference forward: returns List[List[Detection]].
        """
        with torch.no_grad():
            features = self.backbone(x)
            fpn_out = self.fpn([features["p3"], features["p4"], features["p5"]])
            predictions = self.head(fpn_out)

        if self.postprocessor is not None:
            return self.postprocessor(predictions, self.strides, img_shape)
        return predictions

    def unfreeze_backbone(self):
        """Enable backbone training (call before phase 2)."""
        self.backbone.unfreeze()

    def get_param_groups(self, lr, backbone_lr_ratio=0.1, weight_decay=0.0005):
        """
        Return param groups with differential LR for backbone vs head.

        Args:
            lr: base learning rate for FPN + head
            backbone_lr_ratio: fraction of base LR for backbone (e.g. 0.1)
            weight_decay: weight decay
        Returns:
            list of param group dicts
        """
        backbone_params = []
        head_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        param_groups = []
        if backbone_params:
            param_groups.append({
                "params": backbone_params,
                "lr": lr * backbone_lr_ratio,
                "name": "backbone",
            })
        if head_params:
            param_groups.append({
                "params": head_params,
                "lr": lr,
                "name": "head",
            })
        return param_groups

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
