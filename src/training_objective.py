import math
import torch
import torch.nn.functional as F

LAMBDA_BOX=1.0
def decode_offsets(offset, union):
    wh = torch.clamp(union[:, 2:4] - union[:, 0:2], min=1e-6)
    scale = torch.cat([wh, wh], dim=-1)
    return union + offset * scale


def pair_ciou(pred, gt, eps=1e-7):
    """CIoU untuk pasangan xyxy dalam koordinat pixel; mengembalikan CIoU per box."""
    # Agar loss tetap terdefinisi saat box prediksi sementara terbalik.
    px1 = torch.minimum(pred[:, 0], pred[:, 2]); py1 = torch.minimum(pred[:, 1], pred[:, 3])
    px2 = torch.maximum(pred[:, 0], pred[:, 2]); py2 = torch.maximum(pred[:, 1], pred[:, 3])
    gx1, gy1, gx2, gy2 = gt[:, 0], gt[:, 1], gt[:, 2], gt[:, 3]

    pw = (px2 - px1).clamp(min=eps); ph = (py2 - py1).clamp(min=eps)
    gw = (gx2 - gx1).clamp(min=eps); gh = (gy2 - gy1).clamp(min=eps)
    ix1 = torch.maximum(px1, gx1); iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2); iy2 = torch.minimum(py2, gy2)
    intersection = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    union_area = pw * ph + gw * gh - intersection
    iou = intersection / (union_area + eps)

    cx1 = torch.minimum(px1, gx1); cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2); cy2 = torch.maximum(py2, gy2)
    c2 = (cx2 - cx1).square() + (cy2 - cy1).square() + eps
    rho2 = ((px1 + px2 - gx1 - gx2) / 2).square() + ((py1 + py2 - gy1 - gy2) / 2).square()
    v = (4 / math.pi**2) * (torch.atan(gw / gh) - torch.atan(pw / ph)).square()
    with torch.no_grad():
        alpha = v / ((1 - iou).clamp(min=0) + v + eps)
    return iou - (rho2 / c2) - alpha * v


def batch_loss(logits, pred_offsets, labels, targets, union, gt, box_mask):
    classification = F.binary_cross_entropy_with_logits(logits, labels)
    if bool(box_mask.any()):
        pred_box = decode_offsets(pred_offsets[box_mask], union[box_mask])
        target_box = gt[box_mask]
        smooth = F.smooth_l1_loss(pred_offsets[box_mask], targets[box_mask], reduction='mean')
        ciou_penalty = (1.0 - pair_ciou(pred_box, target_box)).mean()
        # Penalti terhadap box prediksi yang terbalik sebelum normalisasi.
        wh = (union[box_mask, 2:4] - union[box_mask, 0:2]).clamp(min=1e-5)
        invalid = (F.relu(pred_box[:, 0] - pred_box[:, 2]) / wh[:, 0]
                   + F.relu(pred_box[:, 1] - pred_box[:, 3]) / wh[:, 1]).mean()
        box = smooth + ciou_penalty + 0.1 * invalid
    else:
        smooth = classification.new_zeros(())
        ciou_penalty = classification.new_zeros(())
        box = classification.new_zeros(())
    return classification + LAMBDA_BOX * box, classification, box

