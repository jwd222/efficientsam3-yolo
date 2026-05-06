import torch


def compute_ap(recall, precision):
    mrec = torch.cat([torch.tensor([0.0]), recall, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([1.0]), precision, torch.tensor([0.0])])

    mpre = torch.cummax(mpre.flip(0), dim=0)[0].flip(0)

    x = torch.where(mrec[1:] != mrec[:-1])[0]
    ap = torch.sum((mrec[x + 1] - mrec[x]) * mpre[x + 1])
    return ap


def evaluate_detections(predictions, targets, num_classes, iou_threshold=0.5):
    """
    Compute mAP@iou_threshold.

    Args:
        predictions: list of lists per image, each det: dict with bbox, score, class_id
        targets: list of lists per image, each target: dict with bbox, class_id
        num_classes: int
        iou_threshold: float
    Returns:
        mAP, per_class_AP dict
    """
    from torchvision.ops import box_iou

    class_aps = {}
    for cls_id in range(num_classes):
        all_scores = []
        all_tp = []
        all_fp = []
        total_gt = 0

        for pred_list, gt_list in zip(predictions, targets):
            gt_cls = [g for g in gt_list if g["class_id"] == cls_id]
            pred_cls = [p for p in pred_list if p["class_id"] == cls_id]
            total_gt += len(gt_cls)

            if len(pred_cls) == 0:
                continue
            if len(gt_cls) == 0:
                all_tp.extend([0.0] * len(pred_cls))
                all_fp.extend([1.0] * len(pred_cls))
                all_scores.extend([p["score"] for p in pred_cls])
                continue

            pred_boxes = torch.tensor([p["bbox"] for p in pred_cls])
            gt_boxes = torch.tensor([g["bbox"] for g in gt_cls])
            ious = box_iou(pred_boxes, gt_boxes)

            matched = set()
            for i in range(len(pred_cls)):
                best_j = -1
                best_iou = iou_threshold
                for j in range(len(gt_cls)):
                    if j not in matched and ious[i, j] > best_iou:
                        best_iou = ious[i, j]
                        best_j = j
                if best_j >= 0:
                    matched.add(best_j)
                    all_tp.append(1.0)
                    all_fp.append(0.0)
                else:
                    all_tp.append(0.0)
                    all_fp.append(1.0)
                all_scores.append(pred_cls[i]["score"])

        if total_gt == 0:
            class_aps[cls_id] = -1
            continue

        if len(all_scores) == 0:
            class_aps[cls_id] = 0.0
            continue

        scores = torch.tensor(all_scores)
        tp = torch.tensor(all_tp)
        fp = torch.tensor(all_fp)

        sort_idx = scores.argsort(descending=True)
        tp = tp[sort_idx]
        fp = fp[sort_idx]

        tp_cumsum = torch.cumsum(tp, dim=0)
        fp_cumsum = torch.cumsum(fp, dim=0)

        recall = tp_cumsum / total_gt
        precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-16)

        ap = compute_ap(recall, precision)
        class_aps[cls_id] = ap.item()

    valid_aps = [v for v in class_aps.values() if v >= 0]
    mAP = sum(valid_aps) / len(valid_aps) if valid_aps else 0.0
    return mAP, class_aps
