"""Helpers for the label A/B bootstrap.

flag_tp     : add a tp column (0/1) to a prediction table.
ap_weighted : AP from (conf, tp, weights, GT count). The weight of a prediction is the
              number of times its cluster was drawn in a bootstrap resample.

AP = precision envelope integrated over 101 recall points, as in Ultralytics 8.4.216 compute_ap.
"""
import numpy as np
import pandas as pd


def _iou(a, b):
    """a [N, 4], b [M, 4] as (x1, y1, x2, y2) -> IoU [N, M]."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def flag_tp(preds, gt, iou_thr=0.5, classes=(1, 2), match="iou"):
    """Return the rows of preds whose cls is in classes, with a tp column.

    preds: one model's predictions with columns image, cls, conf, x1, y1, x2, y2.
    gt   : ground truth with columns image, cls, x1, y1, x2, y2.
    Matching is per image and class, and each GT box gives at most one TP.
    match="iou" : each prediction picks its highest-IoU GT box; if several predictions
                  pick the same box, the most confident one is the TP (Ultralytics val).
    match="conf": in descending confidence, each prediction takes the unused GT box
                  with the highest IoU (COCO style).
    """
    box = ['x1', 'y1', 'x2', 'y2']
    p = preds[preds['cls'].isin(classes)].sort_values('conf', ascending=False, kind='stable').copy()
    p['tp'] = 0
    g_groups = {k: v[box].to_numpy(float) for k, v in gt[gt['cls'].isin(classes)].groupby(['image', 'cls'])}
    tp_col = p.columns.get_loc('tp')
    pos = {k: np.asarray(v) for k, v in p.groupby(['image', 'cls']).indices.items()}
    for key, rows in pos.items():
        if key not in g_groups:
            continue
        iou = _iou(p.iloc[rows][box].to_numpy(float), g_groups[key])
        if match == "iou":
            pi, gi = np.nonzero(iou >= iou_thr)
            if len(pi):
                o = iou[pi, gi].argsort()[::-1]; pi, gi = pi[o], gi[o]
                k = np.unique(pi, return_index=True)[1]; pi, gi = pi[k], gi[k]
                k = np.unique(gi, return_index=True)[1]; pi = pi[k]
                p.iloc[rows[pi], tp_col] = 1
            continue
        used = np.zeros(iou.shape[1], bool)
        for i in range(len(rows)):
            cand = np.where(~used, iou[i], -1.0)
            j = int(cand.argmax())
            if cand[j] >= iou_thr:
                used[j] = True
                p.iat[rows[i], tp_col] = 1
    return p


def ap_weighted(conf, tp, n_gt, w=None):
    """AP from conf [n], tp [n] (0/1), the weighted GT count n_gt, and weights w [n] (default 1).

    Returns nan if n_gt == 0. An integer weight w equals repeating that prediction w times.
    """
    conf = np.asarray(conf, float); tp = np.asarray(tp, float)
    w = np.ones_like(conf) if w is None else np.asarray(w, float)
    if n_gt <= 0:
        return float('nan')
    keep = w > 0
    conf, tp, w = conf[keep], tp[keep], w[keep]
    if len(conf) == 0:
        return 0.0
    o = np.argsort(-conf, kind='stable')
    ctp = np.cumsum((tp * w)[o]); cfp = np.cumsum(((1 - tp) * w)[o])
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp)
    mrec = np.concatenate(([0.0], recall, [recall[-1]], [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum())
