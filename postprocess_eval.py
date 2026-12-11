#!/usr/bin/env python3
"""
postprocess_eval.py -- clean up the nucleus predictions (tiny specks, crescents, holes) and measure whether it helps.

The raw U-Net sometimes makes a half-hearted guess: a thin crescent instead of a nucleus, or a speck too small to be one.
This script
  1. predicts the validation and test photos once with your trained model (saved probabilities are reused),
  2. tries a grid of clean-up settings ON THE VALIDATION PHOTOS ONLY:
       --threshold, minimum area, minimum 'solidity' (area / convex-hull area: crescents score low), closing + hole filling,
       optionally replacing each blob by its convex hull,
  3. picks the best setting by validation object-F1 and reports raw vs cleaned scores on the TEST photos.
Object scoring (uses only what is known):
  TP = an outlined nucleus matched by one predicted blob with IoU >= 0.5
  FN = an outlined nucleus not matched
  FP = a predicted blob that matches no outlined nucleus AND is mostly outside the 'unknown' (ignore) areas, i.e. it sits
       where we know there is no outlined nucleus or on a nucleus it covers badly (crescent/fragment)
  Blobs mostly inside an 'unknown' area are neutral (they may be real, unoutlined nuclei).  F1 = 2TP / (2TP + FP + FN).
Saves postprocess_config.json (best setting) and postprocess_report.md; the function postprocess(prob, cfg) can be reused at inference.

Example
  python postprocess_eval.py --masks nucleus_masks --image-dir cric-export \\
      --stain-clusters finetune_six_crop192/stain_clusters.csv --cls-csv cric-export/classifications.csv \\
      --ckpt nucleus_ft_imagenet/unet_resnet50_cric_nuclei.pth --out nucleus_ft_imagenet
"""
import argparse, itertools, json, sys
from pathlib import Path
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp

try:
    import train_nucleus_unet as T
except ImportError:
    sys.exit("put postprocess_eval.py in the same folder as train_nucleus_unet.py")

K_CLOSE = {r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)) for r in (1, 2, 3, 4, 5)}


def postprocess(prob, cfg):
    """prob: HxW float probabilities. cfg: dict(threshold, min_area, min_solidity, close, hull). Returns a uint8 HxW mask."""
    m = (prob > cfg["threshold"]).astype(np.uint8)
    if cfg["close"]:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, K_CLOSE[cfg["close"]])
    out = np.zeros_like(m)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)      # external contours only = holes get filled
    for c in cnts:
        area = cv2.contourArea(c)
        if area < max(cfg["min_area"], 1):
            continue
        hull = cv2.convexHull(c)
        ha = cv2.contourArea(hull)
        if ha > 0 and area / ha < cfg["min_solidity"]:
            continue
        cv2.drawContours(out, [hull if cfg["hull"] else c], -1, 1, -1)
    return out


def object_counts(pred, inst, ign):
    """TP, FP, FN as described in the module docstring."""
    n, lab = cv2.connectedComponents(pred, connectivity=8)
    ng = int(inst.max())
    tp = fp = 0
    matched_g = set()
    if n > 1 and ng > 0:
        both = (lab > 0) & (inst > 0)
        code = lab[both].astype(np.int64) * (ng + 1) + inst[both].astype(np.int64)
        u, cnt = np.unique(code, return_counts=True)
        pa = np.bincount(lab.ravel(), minlength=n); ga = np.bincount(inst.ravel().astype(np.int64), minlength=ng + 1)
        best = {}
        for cd, ct in zip(u, cnt):
            pl, gl = divmod(int(cd), ng + 1)
            iou = ct / (pa[pl] + ga[gl] - ct)
            if iou >= 0.5:
                best[pl] = gl
        tp_pairs = set(best.items())
        matched_g = {g for _, g in tp_pairs}
        tp = len(best)
    else:
        best = {}
    pa = np.bincount(lab.ravel(), minlength=max(n, 1))
    inign = np.bincount(lab[ign > 0].ravel(), minlength=max(n, 1))
    for pl in range(1, n):
        if pl in best:
            continue
        if inign[pl] / max(pa[pl], 1) <= 0.5:
            fp += 1
    fn = ng - len(matched_g)
    return tp, fp, fn


def score(probs, items, cfg):
    tp = fp = fn = 0; inter = ps = ts = 0.0
    for d in items:
        pred = postprocess(probs[d["photo"]], cfg)
        a, b, c = object_counts(pred, d["inst"], d["ign"])
        tp += a; fp += b; fn += c
        v = 1 - d["ign"]
        inter += float((pred * d["sem"] * v).sum()); ps += float((pred * v).sum()); ts += float((d["sem"] * v).sum())
    return {"obj_F1": 2 * tp / max(2 * tp + fp + fn, 1), "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
            "TP": tp, "FP": fp, "FN": fn, "dice": (2 * inter + 1e-7) / (ps + ts + 1e-7)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--image-dir", required=True, type=Path)
    ap.add_argument("--stain-clusters", required=True, type=Path)
    ap.add_argument("--cls-csv", type=Path)
    ap.add_argument("--test-clusters", default="3,6")
    ap.add_argument("--val-clusters", default="5")
    ap.add_argument("--ckpt", required=True, type=Path, help="the model saved by train_nucleus_unet.py")
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    a = ap.parse_args()
    a.crop = 256
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu")); amp = device.type == "cuda"
    data, _, _, _, _ = T.load_data(a)
    model = smp.Unet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1, activation=None)
    sd = torch.load(a.ckpt, map_location="cpu"); model.load_state_dict(sd.get("state_dict", sd)); model.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    probs = {}
    for part in ("val", "test"):
        for d in data[part]:
            probs[d["photo"]] = T.predict_full(model, d["img"], device, mean, std, amp).astype(np.float16)
    print(f"predicted {len(probs)} validation + test photos")

    raw = {"threshold": 0.5, "min_area": 0, "min_solidity": 0.0, "close": 0, "hull": False}
    grid = [dict(threshold=t, min_area=m, min_solidity=s, close=c, hull=h)
            for t, m, s, c, h in itertools.product([0.3, 0.4, 0.5, 0.6], [0, 150, 250, 400, 500, 650, 800], [0.0, 0.75], [0, 3], [False])]
    print(f"trying {len(grid)} settings on {len(data['val'])} validation photos ...")
    res = []
    for i, cfg in enumerate(grid, 1):
        s = score(probs, data["val"], cfg); res.append((s["obj_F1"], s["dice"], i - 1, s))
        if i % 30 == 0: print(f"  {i}/{len(grid)}")
    res.sort(key=lambda r: (r[0], r[1]), reverse=True)
    best = grid[res[0][2]]
    raw_val = score(probs, data["val"], raw)
    raw_test, best_test = score(probs, data["test"], raw), score(probs, data["test"], best)
    json.dump({"best_config": best, "val_raw": raw_val, "val_best": res[0][3], "test_raw": raw_test, "test_best": best_test},
              open(a.out / "postprocess_config.json", "w"), indent=1)
    f = lambda s: (f"object F1 {s['obj_F1']:.3f} | recall {s['recall']:.3f} | precision {s['precision']:.3f} | "
                   f"TP {s['TP']} FP {s['FP']} FN {s['FN']} | pixel Dice {s['dice']:.3f}")
    lines = ["# Post-processing", "", f"best setting (chosen on validation photos only): `{best}`", "",
             "top 5 on validation:"] + [f"- `{grid[r[2]]}`: {f(r[3])}" for r in res[:5]] + [
            "", f"VALIDATION raw : {f(raw_val)}", f"VALIDATION best: {f(res[0][3])}", "",
            f"TEST raw  (threshold 0.5, no clean-up): {f(raw_test)}", f"TEST best (setting above)           : {f(best_test)}"]
    (a.out / "postprocess_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
