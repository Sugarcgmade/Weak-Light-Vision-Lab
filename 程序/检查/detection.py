"""单目标检测评价。阈值从验证集选择；测试集只评价。"""

import numpy as np


def events(records, match_radius=3.0):
    """一图最多匹配一次；按响应降序匹配，其余候选均计为虚警。"""
    result = []
    for record in records:
        matched = False
        center = record["center"]
        for score, row, col in record["peaks"]:
            distance = None if center is None else float(np.hypot(row-center[0], col-center[1]))
            hit = not matched and distance is not None and distance <= match_radius
            matched |= hit
            result.append((score, int(hit), distance if hit else None))
    return sorted(result, key=lambda item: -item[0])


def evaluate(records, threshold, match_radius=3.0):
    selected = [e for e in events(records, match_radius) if threshold is not None and e[0] >= threshold]
    tp = sum(e[1] for e in selected)
    positives = sum(r["center"] is not None for r in records)
    errors = [e[2] for e in selected if e[1]]
    return {
        "images": len(records), "targets": positives, "tp": tp, "fp": len(selected)-tp,
        "recall": tp / positives if positives else None,
        "fp_per_image": (len(selected)-tp) / len(records) if records else 0.0,
        "mean_location_error": float(np.mean(errors)) if errors else None,
    }


def calibrate(records, budget=0.1, match_radius=3.0):
    """在验证集上最大化检出率；同分时优先少虚警，再优先高阈值。"""
    if not records or not np.isfinite(budget) or budget < 0:
        raise ValueError("需要非空验证集与有限非负虚警预算。")
    ordered = events(records, match_radius)
    best, threshold = (0, 0), None
    tp = fp = i = 0
    while i < len(ordered):
        score = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == score:
            tp += ordered[i][1]
            fp += 1-ordered[i][1]
            i += 1
        if fp / len(records) <= budget and (tp, -fp) > best:
            best, threshold = (tp, -fp), score
    return threshold, evaluate(records, threshold, match_radius)


def curve(records, match_radius=3.0):
    """测试集描述性 FROC 曲线；不据此重新选择参数或工作阈值。"""
    ordered = events(records, match_radius)
    positives = sum(r["center"] is not None for r in records)
    x, y = [0.0], [0.0]
    tp = fp = i = 0
    while i < len(ordered):
        score = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == score:
            tp += ordered[i][1]
            fp += 1-ordered[i][1]
            i += 1
        x.append(fp / len(records))
        y.append(tp / positives if positives else 0.0)
    return x, y
