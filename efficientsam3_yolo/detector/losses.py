import torch
import torch.nn as nn
import torch.nn.functional as F


def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=True, eps=1e-7):
    if xywh:
        b1_x1 = box1[..., 0] - box1[..., 2] / 2
        b1_x2 = box1[..., 0] + box1[..., 2] / 2
        b1_y1 = box1[..., 1] - box1[..., 3] / 2
        b1_y2 = box1[..., 1] + box1[..., 3] / 2
        b2_x1 = box2[..., 0] - box2[..., 2] / 2
        b2_x2 = box2[..., 0] + box2[..., 2] / 2
        b2_y1 = box2[..., 1] - box2[..., 3] / 2
        b2_y2 = box2[..., 1] + box2[..., 3] / 2
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
        b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]

    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)

    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1
    union = w1 * h1 + w2 * h2 - inter + eps

    iou = inter / union

    if CIoU or DIoU or GIoU:
        cw = torch.max(b2_x2, b1_x2) - torch.min(b2_x1, b1_x1)
        ch = torch.max(b2_y2, b1_y2) - torch.min(b2_y1, b1_y1)
        if CIoU or DIoU:
            c2 = cw ** 2 + ch ** 2 + eps
            rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) / 2) ** 2 + \
                   ((b2_y1 + b2_y2 - b1_y1 - b1_y2) / 2) ** 2
            if CIoU:
                v = (4 / torch.pi ** 2) * torch.pow(
                    torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps)), 2
                )
                with torch.no_grad():
                    alpha = v / (1 - iou + v + eps)
                return iou - (rho2 / c2 + v * alpha)
            return iou - rho2 / c2
        c_area = cw * ch + eps
        return iou - (c_area - union) / c_area
    return iou





class TaskAlignedAssigner:
    def __init__(self, topk=13, num_classes=10, alpha=0.5, beta=6.0, eps=1e-9):
        self.topk = topk
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def __call__(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes):
        """
        Args:
            pd_scores: (num_anchors, num_classes) classification logits
            pd_bboxes: (num_anchors, 4) predicted bboxes in xyxy format
            anc_points: (num_anchors, 2) anchor center points in grid coordinates
            gt_labels: (num_gt,) ground truth class labels
            gt_bboxes: (num_gt, 4) ground truth bboxes in xyxy format
        Returns:
            target_labels: (num_anchors,)
            target_bboxes: (num_anchors, 4)
            target_scores: (num_anchors, num_classes)
        """
        num_gt = gt_labels.shape[0]
        num_anchors = pd_scores.shape[0]

        if num_gt == 0:
            device = pd_scores.device
            target_labels = torch.full((num_anchors,), self.num_classes, device=device)
            target_bboxes = torch.zeros((num_anchors, 4), device=device)
            target_scores = torch.zeros((num_anchors, self.num_classes), device=device)
            return target_labels, target_bboxes, target_scores

        gt_labels = gt_labels.long()

        pos_mask = torch.zeros(num_anchors, num_gt, device=pd_scores.device, dtype=torch.bool)
        align_metric = torch.zeros(num_anchors, num_gt, device=pd_scores.device)
        overlaps = torch.zeros(num_anchors, num_gt, device=pd_scores.device)

        for gt_idx in range(num_gt):
            gt_cls = gt_labels[gt_idx]
            if gt_cls >= pd_scores.size(1):
                continue
            bbox_score = pd_scores[:, gt_cls].sigmoid()
            iou = bbox_iou(
                pd_bboxes.unsqueeze(1), gt_bboxes[gt_idx].unsqueeze(0), xywh=False, CIoU=True
            ).squeeze(-1)
            align_metric[:, gt_idx] = bbox_score.pow(self.alpha) * iou.pow(self.beta)
            overlaps[:, gt_idx] = iou

        for gt_idx in range(num_gt):
            if align_metric[:, gt_idx].max() > 0:
                _, topk_idx = align_metric[:, gt_idx].topk(self.topk, dim=0)
                pos_mask[topk_idx, gt_idx] = True

        fg_mask = pos_mask.any(dim=-1)

        target_gt_idx = pos_mask.float().argmax(dim=-1)
        align_scores = align_metric[torch.arange(num_anchors, device=pos_mask.device), target_gt_idx]
        fg_mask &= align_scores > 0

        target_labels = torch.full((num_anchors,), self.num_classes, device=pd_scores.device)
        target_bboxes = torch.zeros((num_anchors, 4), device=pd_scores.device)
        target_scores = torch.zeros((num_anchors, self.num_classes), device=pd_scores.device)

        if fg_mask.sum() > 0:
            fg_gt_idx = target_gt_idx[fg_mask]
            target_labels[fg_mask] = gt_labels[fg_gt_idx]
            target_bboxes[fg_mask] = gt_bboxes[fg_gt_idx]

            pos_align_metric = align_metric[fg_mask].amax(dim=-1, keepdim=True)
            pos_overlaps = overlaps[fg_mask].gather(1, fg_gt_idx.unsqueeze(1))
            pos_overlaps = pos_overlaps.clamp(min=self.eps)
            norm_align = (align_metric[fg_mask] * pos_align_metric / pos_overlaps).amax(dim=-1, keepdim=True)
            target_scores[fg_mask] = norm_align
            target_scores[fg_mask, gt_labels[fg_gt_idx]] = 1.0

        return target_labels, target_bboxes, target_scores


class DetectionLoss(nn.Module):
    def __init__(self, num_classes, reg_max=16, strides=None):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.strides = strides or [8, 16, 32]

        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.assigner = TaskAlignedAssigner(topk=13, num_classes=num_classes)

        proj = torch.arange(reg_max, dtype=torch.float, requires_grad=False)
        self.register_buffer("proj", proj)

    def _make_anchors(self, feats, strides):
        anchor_points = []
        stride_t = []
        for i, (cls_feat, _) in enumerate(feats):
            _, _, h, w = cls_feat.shape
            sy = torch.arange(h, device=cls_feat.device, dtype=torch.float) + 0.5
            sx = torch.arange(w, device=cls_feat.device, dtype=torch.float) + 0.5
            sy, sx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_points.append(torch.stack([sx, sy], dim=-1).reshape(-1, 2))
            stride_t.append(torch.full((h * w,), strides[i], device=cls_feat.device, dtype=torch.float))
        return torch.cat(anchor_points), torch.cat(stride_t)

    @staticmethod
    def _preprocess_targets(targets, batch_size, img_size):
        gt_per_image = []
        for b in range(batch_size):
            mask = targets[:, 0].long() == b
            if mask.sum() > 0:
                gt = targets[mask, 1:].clone()
                gt[:, 1] *= img_size
                gt[:, 2] *= img_size
                gt[:, 3] *= img_size
                gt[:, 4] *= img_size
                gt_per_image.append(gt)
            else:
                gt_per_image.append(torch.zeros(0, 5, device=targets.device))
        return gt_per_image

    @staticmethod
    def _dist2bbox(lt_dist, rb_dist, anchor_points):
        lt = anchor_points - lt_dist
        rb = anchor_points + rb_dist
        return torch.cat([lt, rb], dim=-1)

    @staticmethod
    def _bbox2dist(anchor_points, bbox_xyxy, reg_max):
        lt = anchor_points - bbox_xyxy[..., :2]
        rb = bbox_xyxy[..., 2:] - anchor_points
        lt = lt.clamp(0, reg_max - 1.01)
        rb = rb.clamp(0, reg_max - 1.01)
        return torch.cat([lt, rb], dim=-1)

    def forward(self, predictions, targets, img_size=1008):
        device = predictions[0]["cls"].device
        batch_size = predictions[0]["cls"].size(0)
        feats = [(p["cls"], p["reg"]) for p in predictions]

        anchor_points, stride_tensor = self._make_anchors(feats, self.strides)

        pred_scores = torch.cat([f[0].permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes) for f in feats], dim=1)
        pred_dist = torch.cat([f[1].permute(0, 2, 3, 1).reshape(batch_size, -1, 4 * self.reg_max) for f in feats], dim=1)

        pred_dist_reshaped = pred_dist.reshape(batch_size, -1, 4, self.reg_max)
        lt_dist = pred_dist_reshaped[..., :2, :].softmax(dim=-1) @ self.proj
        rb_dist = pred_dist_reshaped[..., 2:, :].softmax(dim=-1) @ self.proj
        pred_bboxes = self._dist2bbox(lt_dist, rb_dist, anchor_points) * stride_tensor.unsqueeze(-1)

        gt_per_image = self._preprocess_targets(targets, batch_size, img_size)

        total_loss = torch.zeros(1, device=device)
        total_cls = torch.zeros(1, device=device)
        total_box = torch.zeros(1, device=device)
        total_dfl = torch.zeros(1, device=device)
        num_pos = 0

        for b in range(batch_size):
            gt_b = gt_per_image[b]
            if gt_b.shape[0] == 0:
                continue

            gt_labels = gt_b[:, 0]
            gt_bboxes_xywh = gt_b[:, 1:5]
            
            gt_bboxes_xyxy = torch.cat([
                gt_bboxes_xywh[:, :2] - gt_bboxes_xywh[:, 2:] / 2,
                gt_bboxes_xywh[:, :2] + gt_bboxes_xywh[:, 2:] / 2,
            ], dim=-1)

            target_labels, target_bboxes, target_scores = self.assigner(
                pred_scores[b], pred_bboxes[b], anchor_points, gt_labels, gt_bboxes_xyxy
            )

            fg_mask = target_scores.sum(dim=-1) > 0
            num_pos += fg_mask.sum()

            if fg_mask.sum() > 0:
                loss_cls = self.bce(pred_scores[b][fg_mask], target_scores[fg_mask]).sum()
                total_cls += loss_cls

                loss_box = bbox_iou(pred_bboxes[b][fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
                total_box += loss_box.sum()

                gt_bboxes_grid = target_bboxes[fg_mask] / stride_tensor[fg_mask].unsqueeze(-1)
                target_dist = self._bbox2dist(anchor_points[fg_mask], gt_bboxes_grid, self.reg_max)
                target_left = target_dist[..., :2].long().clamp(0, self.reg_max - 1)
                target_right = (target_dist[..., 2:] - 1).long().clamp(0, self.reg_max - 1)
                weight_right = (target_dist[..., 2:] - target_dist[..., 2:].floor()).clamp(0)
                weight_left = (1 - weight_right).clamp(0)

                pred_dist_fg = pred_dist[b][fg_mask].reshape(-1, 4, self.reg_max)
                tl = target_left.reshape(-1, 2)
                tr = target_right.reshape(-1, 2)
                wl = weight_left.reshape(-1, 2)
                wr = weight_right.reshape(-1, 2)

                loss_dfl = torch.zeros(1, device=device)
                for dim_idx in range(4):
                    dist_idx = dim_idx // 2
                    target_l = tl[:, dist_idx]
                    target_r = tr[:, dist_idx]
                    w_l = wl[:, dist_idx]
                    w_r = wr[:, dist_idx]
                    loss_dfl = loss_dfl + (
                        F.cross_entropy(pred_dist_fg[:, dim_idx], target_l, reduction="none") * w_l +
                        F.cross_entropy(pred_dist_fg[:, dim_idx], target_r, reduction="none") * w_r
                    ).sum()
                total_dfl += loss_dfl

        num_pos = max(float(num_pos), 1.0)
        total_cls /= num_pos
        total_box /= num_pos
        total_dfl /= num_pos

        loss = total_cls * 1.0 + total_box * 7.5 + total_dfl * 1.5
        return loss, {"cls": total_cls, "box": total_box, "dfl": total_dfl}
