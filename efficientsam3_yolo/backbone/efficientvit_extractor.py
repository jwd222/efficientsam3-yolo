import torch
import torch.nn as nn


def _import_efficientvit_backbone_b2():
    from sam3.backbones.efficientvit import efficientvit_backbone_b2
    return efficientvit_backbone_b2


class EfficientViTFeatureExtractor(nn.Module):
    """
    Extracts multi-scale features P3/P4/P5 from EfficientViT-B2.

    Feature map sizes at 1008x1008 input:
        P3: 126x126,  96 channels (stride 8)
        P4:  63x63,  192 channels (stride 16)
        P5:  31x31,  384 channels (stride 32)
    """

    STAGE_CHANNELS = {2: 96, 3: 192, 4: 384}

    def __init__(self, checkpoint_path=None, freeze=True):
        super().__init__()
        self.backbone = _import_efficientvit_backbone_b2()()

        if checkpoint_path is not None:
            self._load_weights(checkpoint_path)

        if freeze:
            self.eval()
            for param in self.parameters():
                param.requires_grad = False

    def unfreeze(self):
        """Enable gradient computation for backbone parameters (used in phase 2)."""
        self.train()
        for param in self.parameters():
            param.requires_grad = True

    def _load_weights(self, checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            ckpt = ckpt["model"]

        OUTER_PREFIXES = [
            "detector.backbone.vision_backbone.trunk.model.",
            "backbone.vision_backbone.trunk.model.",
        ]
        INNER_PREFIXES = [
            "backbone.model.",
        ]
        BACKBONE_KEY_PREFIXES = ("input_stem.", "stages.")

        backbone_sd = {}
        for k, v in ckpt.items():
            matched_outer = None
            for prefix in OUTER_PREFIXES:
                if k.startswith(prefix):
                    matched_outer = prefix
                    break
            if matched_outer is None:
                continue

            clean_key = k[len(matched_outer):]

            for inner in INNER_PREFIXES:
                if clean_key.startswith(inner):
                    clean_key = clean_key[len(inner):]
                    break

            if clean_key.startswith(BACKBONE_KEY_PREFIXES):
                backbone_sd[clean_key] = v

        missing, unexpected = self.backbone.load_state_dict(backbone_sd, strict=False)
        loaded = len(backbone_sd) - len(unexpected)
        print(
            f"Backbone loaded: {loaded}/{len(backbone_sd)} keys matched, "
            f"missing={len(missing)}, unexpected={len(unexpected)}"
        )
        if len(missing) > 0 or len(unexpected) > 0:
            print(f"  Sample missing: {missing[:3]}")
            print(f"  Sample unexpected: {unexpected[:3]}")

    def forward(self, x):
        outputs = self.backbone(x)
        return {
            "p3": outputs["stage2"],
            "p4": outputs["stage3"],
            "p5": outputs["stage4"],
        }

    @staticmethod
    def get_stage_channels():
        return [96, 192, 384]

    @staticmethod
    def get_strides():
        return [8, 16, 32]
