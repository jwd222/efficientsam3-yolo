import torch
import torch.nn as nn
import torchvision


class DetectionPostprocessor:
    """
    DFL decode -> confidence filter -> NMS -> scale to original image.
    """

    def __init__(self, conf_threshold=0.25, iou_threshold=0.45, max_detections=300, reg_max=16, input_size=(1008, 1008)):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.reg_max = reg_max
        self.input_size = input_size

        proj = torch.arange(reg_max, dtype=torch.float)
        self.register_buffer_proj(proj)

    def register_buffer_proj(self, proj):
        self.proj = proj

    def __call__(self, raw_preds, strides, img_shape):
        """
        Args:
            raw_preds: list of {cls, reg} per scale
            strides: [8, 16, 32]
            img_shape: (H, W) original image shape
        Returns:
            list of dicts per image: [{bbox: [x1,y1,x2,y2], score, class_id}, ...]
        """
        device = raw_preds[0]["cls"].device
        proj = self.proj.to(device)
        batch_size = raw_preds[0]["cls"].size(0)

        all_cls = []
        all_bboxes = []

        for i, pred in enumerate(raw_preds):
            cls_feat = pred["cls"]
            reg_feat = pred["reg"]
            B, _, H, W = cls_feat.shape
            stride = strides[i]

            cls_feat = cls_feat.permute(0, 2, 3, 1).reshape(B, H * W, -1)
            reg_feat = reg_feat.permute(0, 2, 3, 1).reshape(B, H * W, 4 * self.reg_max)

            grid_y = torch.arange(H, device=device, dtype=torch.float) + 0.5
            grid_x = torch.arange(W, device=device, dtype=torch.float) + 0.5
            grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
            grid = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2) * stride

            scores = cls_feat.sigmoid()
            reg_reshaped = reg_feat.reshape(B, H * W, 4, self.reg_max)
            lt_dist = reg_reshaped[..., :2, :].softmax(dim=-1) @ proj
            rb_dist = reg_reshaped[..., 2:, :].softmax(dim=-1) @ proj
            lt = grid - lt_dist * stride
            rb = grid + rb_dist * stride
            bboxes = torch.cat([lt, rb], dim=-1)

            all_cls.append(scores)
            all_bboxes.append(bboxes)

        all_cls = torch.cat(all_cls, dim=1)
        all_bboxes = torch.cat(all_bboxes, dim=1)

        results = []
        for b in range(batch_size):
            scores_b = all_cls[b]
            bboxes_b = all_bboxes[b]

            conf, class_ids = scores_b.max(dim=-1)
            mask = conf > self.conf_threshold

            if mask.sum() == 0:
                results.append([])
                continue

            conf = conf[mask]
            bboxes_b = bboxes_b[mask]
            class_ids = class_ids[mask]

            keep = torchvision.ops.nms(bboxes_b, conf, self.iou_threshold)
            keep = keep[:self.max_detections]

            dets = []
            for k in keep:
                x1, y1, x2, y2 = bboxes_b[k].tolist()
                scale_x = img_shape[1] / self.input_size[1] if img_shape else 1.0
                scale_y = img_shape[0] / self.input_size[0] if img_shape else 1.0
                dets.append({
                    "bbox": [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y],
                    "score": conf[k].item(),
                    "class_id": class_ids[k].item(),
                })
            results.append(dets)

        return results
