#!/usr/bin/env python3
"""
pipeline.py -- photo -> nuclei -> six-class Bethesda grade for every nucleus.   (research prototype)

  1. nucleus U-Net (train_nucleus_unet.py) predicts a probability map for the whole photo
  2. post-processing (postprocess_eval.py best setting) removes crescents, specks and holes
  3. every remaining blob is one "cell": a 192x192 window is cut around its centre
  4. the six-class classifier (train_final_classifier.py) grades it: NILM, ASC-US, LSIL, ASC-H, HSIL, SCC

Outputs in --out:
  overlays/<photo>_overlay.png   photo with each nucleus outlined and coloured by grade
  cells.csv                      one row per nucleus: photo, x, y, area, grade, confidence, p_<grade>..., p_ASC-H_or_worse
  summary.csv                    one row per photo: nucleus count, count per grade, worst grade
  masks/<photo>_nuclei.png       (--save-masks) instance masks, 16-bit, pixel value = nucleus_id in cells.csv
  eval_report.md, eval_cells.csv, eval_confusion.csv   (only with --cls-csv, see below)

Examples
  # any photos (no labels needed)
  python pipeline.py --nucleus-ckpt nucleus_ft_dataset_a/unet_resnet50_cric_nuclei.pth \
      --classifier classifier_all/classifier_all.pth --image cric-export/SOME_PHOTO.png --out pipeline_out

  # honest end-to-end test on photos neither model trained on (stain clusters 3 and 6)
  python pipeline.py --nucleus-ckpt nucleus_ft_dataset_a/unet_resnet50_cric_nuclei.pth \
      --classifier classifier_holdout/classifier_holdout.pth \
      --image-dir cric-export --stain-clusters embedding_results_six/stain_clusters.csv --only-clusters 3,6 \
      --cls-csv cric-export/classifications.csv --out pipeline_eval

Evaluation (--cls-csv): every graded cell in the processed photos is matched to a detected nucleus (the point
lies inside it, or within --match-radius px of its centre).  Reports how many graded cells were found and how
the pipeline's grade compares with the true grade, next to the same classifier run on crops centred on the true
points ("oracle centring"), which isolates what the detector costs.  Detected nuclei with no graded cell nearby
are listed by predicted grade: most are unannotated cells, so they are NOT counted as errors.
The test is only fair if neither model saw the photos: use a classifier trained with --exclude-clusters 3,6 and
--only-clusters 3,6 (the nucleus model held out clusters 3 and 6 for its test).
Needs compare_embeddings.py, finetune_classifier.py, train_nucleus_unet.py, postprocess_eval.py in the same folder.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import segmentation_models_pytorch as smp

try:
    import compare_embeddings as ce
    import finetune_classifier as FC
    import train_nucleus_unet as T
    import postprocess_eval as PP
except ImportError as e:
    sys.exit(f"{e}\nput pipeline.py in the same folder as compare_embeddings.py, finetune_classifier.py, "
             "train_nucleus_unet.py and postprocess_eval.py")

BEST_PP = {"threshold": 0.6, "min_area": 250, "min_solidity": 0.75, "close": 0, "hull": False}
# BGR colours, low -> high grade (green -> yellow -> orange -> red -> dark red -> purple); labels are drawn too
COLORS = {"NILM": (80, 175, 76), "ASC-US": (0, 215, 255), "LSIL": (0, 140, 255),
          "ASC-H": (60, 60, 235), "HSIL": (40, 20, 170), "SCC": (160, 40, 150)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# --------------------------------------------------------------------------- models
def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_nucleus_model(path, device):
    model = smp.Unet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1, activation=None)
    sd = torch.load(path, map_location="cpu")
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    model.load_state_dict({k.removeprefix("module."): v for k, v in sd.items()})
    return model.to(device).eval()


def load_classifier(path, device):
    ck = torch.load(path, map_location="cpu")
    if list(ck["classes"]) != list(ce.CLASSES):
        sys.exit(f"{path} was trained with classes {ck['classes']} but this folder's scripts use {ce.CLASSES}")
    model = FC.CellClassifier("random", None, 0.0)       # architecture only; real weights come from the file
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


# --------------------------------------------------------------------------- steps
def find_nuclei(mask):
    """mask: uint8 0/1. Returns (instance label image, list of dicts)."""
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        rows.append({"nucleus_id": i, "x": float(cents[i][0]), "y": float(cents[i][1]), "area": int(area),
                     "bx": int(x), "by": int(y), "bw": int(w), "bh": int(h), "rescued": False})
    return lab, rows


def rescue_small(prob, mask, lab, recs, cfg, radius=21, min_area=40, max_overlap=0.25):
    """Give the blobs the clean-up threw away (too small, or crescent shaped) a second chance.

    Every raw blob (prob > threshold) that the clean-up removed completely is replaced by a CIRCLE of the given radius
    (px; 21 px = the area of a median outlined nucleus, about 1,400 px) centred on the blob, and graded like any other
    nucleus.  Guards against the obvious problems:
      * blobs with fewer than min_area pixels are ignored (pure noise);
      * a circle that covers more than max_overlap of already detected nuclei is dropped (those blobs are usually
        crescents or specks next to a nucleus that was found);
      * circles never take pixels away from a detected nucleus, and never overlap each other.
    Returns the new label image and records (rescued records carry rescued=True)."""
    raw = (prob > cfg["threshold"]).astype(np.uint8)
    n, rl, st, cen = cv2.connectedComponentsWithStats(raw, connectivity=8)
    H, W = raw.shape
    cand = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < min_area:
            continue
        sub = rl[y:y + h, x:x + w] == i
        if (mask[y:y + h, x:x + w][sub] > 0).any():
            continue                                         # (part of) a nucleus that was kept
        cand.append((area, float(cen[i][0]), float(cen[i][1])))
    lab = lab.copy()
    recs = list(recs)
    nid = int(lab.max()) + 1
    yy, xx = np.ogrid[:H, :W]
    for area, cx, cy in sorted(cand, reverse=True):
        x0, x1 = max(0, int(cx - radius) - 1), min(W, int(cx + radius) + 2)
        y0, y1 = max(0, int(cy - radius) - 1), min(H, int(cy + radius) + 2)
        circ = ((xx[:, x0:x1] - cx) ** 2 + (yy[y0:y1] - cy) ** 2) <= radius ** 2
        if circ.sum() == 0:
            continue
        sub = lab[y0:y1, x0:x1]
        if (sub[circ] > 0).mean() > max_overlap:
            continue
        paint = circ & (sub == 0)
        sub[paint] = nid
        ys, xs = np.nonzero(paint)
        recs.append({"nucleus_id": nid, "x": cx, "y": cy, "area": int(paint.sum()), "bx": int(xs.min() + x0),
                     "by": int(ys.min() + y0), "bw": int(xs.max() - xs.min() + 1), "bh": int(ys.max() - ys.min() + 1),
                     "rescued": True})
        nid += 1
    return lab, recs


def cut_windows(rgb, centres, crop):
    """crop x crop window centred on each (x, y) (0-based pixel coordinates); reflect-padded like the training windows."""
    pad = crop // 2
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    h, w = rgb.shape[:2]
    out = np.empty((len(centres), crop, crop, 3), np.uint8)
    for j, (x, y) in enumerate(centres):
        cx = int(np.clip(round(x), 0, w - 1))
        cy = int(np.clip(round(y), 0, h - 1))
        out[j] = padded[cy:cy + crop, cx:cx + crop]
    return out


@torch.inference_mode()
def grade(model, windows, device, mean, std, batch, tta):
    """windows: N x crop x crop x 3 uint8 -> N x 6 probabilities (optionally averaged over 4 flips/turns)."""
    out, amp = [], device.type == "cuda"
    for s in range(0, len(windows), batch):
        x = FC.to_input(torch.from_numpy(windows[s:s + batch]), device, mean, std, False, False, 0)
        views = [x, x.flip(3), x.flip(2), torch.rot90(x, 1, (2, 3))] if tta else [x]
        p = 0
        for v in views:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                p = p + torch.softmax(model(v).float(), 1)
        out.append((p / len(views)).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, ce.C), np.float32)


def draw_overlay(bgr, lab, recs, label_all):
    h, w = bgr.shape[:2]
    layer = bgr.copy()
    outline = []
    for r in recs:
        x0, y0, bw, bh = r["bx"], r["by"], r["bw"], r["bh"]
        sub = (lab[y0:y0 + bh, x0:x0 + bw] == r["nucleus_id"]).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(x0, y0))
        col = COLORS[r["grade"]]
        cv2.drawContours(layer, cnts, -1, col, -1)
        outline.append((cnts, col, r.get("rescued", False)))
    out = cv2.addWeighted(layer, 0.35, bgr, 0.65, 0)
    for cnts, col, resc in outline:
        cv2.drawContours(out, cnts, -1, col, 2)
        if resc:
            cv2.drawContours(out, cnts, -1, (255, 255, 255), 1)       # thin white ring = rescued circle
    fs = max(0.45, w / 2200)
    for r in recs:
        if r["grade"] == "NILM" and not label_all:
            continue
        txt = f"{r['grade']} {r['confidence'] * 100:.0f}%" + ("*" if r.get("rescued") else "")
        org = (max(2, int(r["x"]) - 30), max(14, r["by"] - 6))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    counts = {c: sum(r["grade"] == c for r in recs) for c in ce.CLASSES}
    step = int(26 * fs / 0.45 * 0.8)
    cv2.rectangle(out, (0, 0), (int(150 * fs / 0.45), 16 + step * len(ce.CLASSES)), (255, 255, 255), -1)   # legend panel
    for i, c in enumerate(ce.CLASSES):                      # legend with counts
        y = 10 + i * step
        cv2.rectangle(out, (8, y), (8 + 16, y + 16), COLORS[c], -1)
        cv2.putText(out, f"{c}: {counts[c]}", (30, y + 14), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- evaluation
def metrics(y, pred):
    f1, rec, cm, present = ce.macro_f1(y, pred)
    return {"n": int(len(y)), "accuracy": float((pred == y).mean()), "macro_F1": float(f1),
            "ordinal_MAE": float(np.abs(pred - y).mean()),
            "high_risk_acc(low vs ASC-H+)": float((ce.HIGH_RISK[pred] == ce.HIGH_RISK[y]).mean()),
            "recall": {c: (float(rec[i]) if present[i] else None) for i, c in enumerate(ce.CLASSES)}}, cm


def match_graded(gt, lab, recs, radius):
    """For each graded point: id of the detected nucleus containing it, else nearest centre within radius, else 0."""
    h, w = lab.shape
    cx = np.array([r["x"] for r in recs]) if recs else np.zeros(0)
    cy = np.array([r["y"] for r in recs]) if recs else np.zeros(0)
    ids = np.array([r["nucleus_id"] for r in recs]) if recs else np.zeros(0, int)
    out = []
    for x, y in zip(gt.x.values - 1, gt.y.values - 1):      # csv coordinates are 1-based
        xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
        if lab[yi, xi] > 0:
            out.append(int(lab[yi, xi])); continue
        if len(ids):
            d = np.hypot(cx - x, cy - y)
            j = int(d.argmin())
            if d[j] <= radius:
                out.append(int(ids[j])); continue
        out.append(0)
    return out


def write_eval(out, gt_rows, extra_grades, a):
    ev = pd.DataFrame(gt_rows)
    ev.to_csv(out / "eval_cells.csv", index=False)
    n_all = len(ev)
    det = ev[ev.nucleus_id > 0]
    lines = ["# End-to-end evaluation", "",
             f"photos: {ev.image_filename.nunique()} | graded cells: {n_all} | matched to a detected nucleus: "
             f"{len(det)} ({len(det) / max(n_all, 1):.1%}) | match radius {a.match_radius}px (or point inside the nucleus)", ""]
    lines.append("detection rate per true grade: " + ", ".join(
        f"{c} {(det.true == i).sum()}/{(ev.true == i).sum()}" for i, c in enumerate(ce.CLASSES)))
    lines.append(f"graded correctly out of ALL graded cells (cells the detector missed count as wrong): "
                 f"{int((det.true == det.pred).sum())}/{n_all} = {(det.true == det.pred).sum() / max(n_all, 1):.1%}")
    y_true, y_pipe, y_orc = det.true.values, det.pred.values, det.pred_oracle.values
    mp, cm_p = metrics(y_true, y_pipe)
    mo, _ = metrics(y_true, y_orc)
    mo_all, _ = metrics(ev.true.values, ev.pred_oracle.values)
    lines += ["", "| | cells | accuracy | macro-F1 | ordinal MAE | low vs ASC-H+ acc |", "|---|---|---|---|---|---|"]
    for name, m in [("pipeline grade (detected cells)", mp),
                    ("oracle-centred crops, same cells", mo),
                    ("oracle-centred crops, ALL graded cells", mo_all)]:
        lines.append(f"| {name} | {m['n']} | {m['accuracy']:.3f} | {m['macro_F1']:.3f} | {m['ordinal_MAE']:.3f} | "
                     f"{m['high_risk_acc(low vs ASC-H+)']:.3f} |")
    lines += ["", "per-class recall, pipeline: " + ", ".join(
        f"{c} {mp['recall'][c]:.2f}" if mp["recall"][c] is not None else f"{c} n/a" for c in ce.CLASSES)]
    pd.DataFrame(cm_p, index=[f"true_{c}" for c in ce.CLASSES], columns=[f"pred_{c}" for c in ce.CLASSES]).to_csv(
        out / "eval_confusion.csv")
    tot = sum(extra_grades.values())
    lines += ["", f"detected nuclei with no graded cell nearby: {tot} -> predicted "
              + ", ".join(f"{c} {extra_grades.get(c, 0)}" for c in ce.CLASSES)
              + "  (mostly unannotated cells; not scored as errors. A high ASC-H+ count here is worth a visual look.)",
              "", "confusion matrix (rows true, columns pipeline): eval_confusion.csv",
              "Caveats: detected cells are the easier ones (finding rate differs by grade, see above), so the pipeline "
              "row is not comparable to the cross-validated 0.58 macro-F1; SCC has very few cells here."]
    (out / "eval_report.md").write_text("\n".join(lines))
    print("\n".join(lines))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nucleus-ckpt", required=True, type=Path)
    ap.add_argument("--classifier", required=True, type=Path)
    ap.add_argument("--image", type=Path, nargs="*", default=[], help="one or more photos")
    ap.add_argument("--image-dir", type=Path, help="all photos in this folder")
    ap.add_argument("--stain-clusters", type=Path, help="stain_clusters.csv (with --only-clusters)")
    ap.add_argument("--only-clusters", default="", help="keep only photos from these stain clusters, e.g. 3,6")
    ap.add_argument("--limit", type=int, default=0, help="random subset of this many photos")
    ap.add_argument("--cls-csv", type=Path, help="corrected classifications.csv: enables the evaluation")
    ap.add_argument("--match-radius", type=float, default=25.0)
    ap.add_argument("--pp-config", type=Path, help="postprocess_config.json (default: the validated best setting)")
    ap.add_argument("--rescue", action="store_true",
                    help="replace blobs the clean-up removes (too small / crescent) by a circle of a typical nucleus and grade them too")
    ap.add_argument("--rescue-radius", type=float, default=21.0, help="circle radius in px (21 = median outlined nucleus area)")
    ap.add_argument("--rescue-min-area", type=int, default=40, help="ignore raw blobs smaller than this (noise)")
    ap.add_argument("--rescue-overlap", type=float, default=0.25, help="drop a circle that covers more than this share of detected nuclei")
    ap.add_argument("--tta", action="store_true", help="average the grade over 4 flips/turns (4x slower, slightly steadier)")
    ap.add_argument("--label-all", action="store_true", help="also write the label on NILM nuclei")
    ap.add_argument("--save-masks", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=Path, default=Path("pipeline_out"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    files = [p for p in a.image]
    if a.image_dir:
        files += sorted(p for p in a.image_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    if a.only_clusters:
        if not a.stain_clusters:
            sys.exit("--only-clusters needs --stain-clusters")
        keep = {int(c) for c in a.only_clusters.split(",")}
        mp = pd.read_csv(a.stain_clusters).set_index("image_filename").stain_cluster
        files = [p for p in files if p.name in mp.index and int(mp[p.name]) in keep]
    if a.limit and len(files) > a.limit:
        rng = np.random.default_rng(a.seed)
        files = sorted((files[i] for i in rng.choice(len(files), a.limit, replace=False)), key=str)
    if not files:
        sys.exit("no photos to process (use --image or --image-dir)")

    device = pick_device(a.device)
    amp = device.type == "cuda"
    print(f"device: {device} | {len(files)} photos")
    cfg = dict(BEST_PP)
    if a.pp_config:
        cfg = json.loads(a.pp_config.read_text())["best_config"]
    print("post-processing:", cfg)
    nuc, (clf, ck) = load_nucleus_model(a.nucleus_ckpt, device), load_classifier(a.classifier, device)
    crop = int(ck["crop"])
    n_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    n_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    c_mean = torch.tensor(ck["mean"], device=device).view(1, 3, 1, 1)
    c_std = torch.tensor(ck["std"], device=device).view(1, 3, 1, 1)

    seen = ck.get("trained_on_images")
    if a.cls_csv:
        if seen is None:
            print("WARNING: this classifier file does not list its training photos; assuming it saw them all -> "
                  "the evaluation is optimistic. Use train_final_classifier.py --exclude-clusters 3,6.")
        else:
            leak = [p.name for p in files if p.name in set(seen)]
            if leak:
                print(f"WARNING: the classifier trained on {len(leak)} of these {len(files)} photos -> "
                      "the evaluation is optimistic.")
            else:
                print("classifier never saw these photos (good).")

    gt_all = None
    if a.cls_csv:
        g = pd.read_csv(a.cls_csv, dtype={"image_filename": str}).rename(
            columns={"nucleus_x": "x", "nucleus_y": "y", "bethesda_system": "label"})
        labs = set(g.label.dropna().astype(str))
        if "undefined" in labs or "NILM" not in labs:
            sys.exit(f"{a.cls_csv} still has the old, shifted grade names; use the corrected classifications.csv")
        g = g[g.label.isin(ce.CLASSES)].copy()
        g["x"], g["y"] = pd.to_numeric(g.x, errors="coerce"), pd.to_numeric(g.y, errors="coerce")
        gt_all = g.dropna(subset=["x", "y"])
        gt_all["true"] = gt_all.label.map(ce.CLASS_IDX)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "overlays").mkdir(exist_ok=True)
    if a.save_masks:
        (a.out / "masks").mkdir(exist_ok=True)
    cell_rows, sum_rows, eval_rows, extra = [], [], [], {}
    t0 = time.time()
    for k, path in enumerate(files, 1):
        bgr = cv2.imread(str(path))
        if bgr is None:
            print(f"  could not read {path}, skipped"); continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        prob = T.predict_full(nuc, rgb, device, n_mean, n_std, amp)
        mask = PP.postprocess(prob, cfg)
        lab, recs = find_nuclei(mask)
        if a.rescue:
            lab, recs = rescue_small(prob, mask, lab, recs, cfg, a.rescue_radius, a.rescue_min_area, a.rescue_overlap)
        if recs:
            probs = grade(clf, cut_windows(rgb, [(r["x"], r["y"]) for r in recs], crop), device, c_mean, c_std, a.batch, a.tta)
        else:
            probs = np.zeros((0, ce.C), np.float32)
        for r, p in zip(recs, probs):
            gi = int(p.argmax())
            r.update(grade=ce.CLASSES[gi], grade_idx=gi, confidence=float(p[gi]), p_high=float(p[3:].sum()), probs=p)
            cell_rows.append({"image_filename": path.name, "nucleus_id": r["nucleus_id"], "x": round(r["x"], 1),
                              "y": round(r["y"], 1), "area_px": r["area"], "rescued": bool(r.get("rescued")), "grade": r["grade"],
                              "confidence": round(r["confidence"], 3),
                              **{f"p_{c}": round(float(p[i]), 3) for i, c in enumerate(ce.CLASSES)},
                              "p_ASC-H_or_worse": round(r["p_high"], 3)})
        cnt = {c: sum(r["grade"] == c for r in recs) for c in ce.CLASSES}
        worst = max((r["grade_idx"] for r in recs), default=-1)
        sum_rows.append({"image_filename": path.name, "n_nuclei": len(recs), "n_rescued": sum(bool(r.get("rescued")) for r in recs), **{f"n_{c}": cnt[c] for c in ce.CLASSES},
                         "worst_grade": ce.CLASSES[worst] if worst >= 0 else "none",
                         "n_ASC-H_or_worse": sum(cnt[c] for c in ce.CLASSES[3:])})
        cv2.imwrite(str(a.out / "overlays" / f"{path.stem}_overlay.png"), draw_overlay(bgr, lab, recs, a.label_all))
        if a.save_masks:
            cv2.imwrite(str(a.out / "masks" / f"{path.stem}_nuclei.png"), lab.astype(np.uint16))

        if gt_all is not None:
            gt = gt_all[gt_all.image_filename == path.name]
            if len(gt):
                m = match_graded(gt, lab, recs, a.match_radius)
                orc = grade(clf, cut_windows(rgb, list(zip(gt.x.values - 1, gt.y.values - 1)), crop), device, c_mean, c_std, a.batch, a.tta)
                by_id = {r["nucleus_id"]: r for r in recs}
                for (_, row), nid, po in zip(gt.iterrows(), m, orc):
                    eval_rows.append({"image_filename": path.name, "x": row.x, "y": row.y, "true": int(row.true),
                                      "nucleus_id": nid, "pred": by_id[nid]["grade_idx"] if nid else -1,
                                      "pred_oracle": int(po.argmax())})
                used = set(m)
                for r in recs:
                    if r["nucleus_id"] not in used:
                        extra[r["grade"]] = extra.get(r["grade"], 0) + 1
        print(f"[{k}/{len(files)}] {path.name}: {len(recs)} nuclei "
              + " ".join(f"{c}:{n}" for c, n in cnt.items() if n) + f" | {time.time() - t0:.0f}s", flush=True)

    pd.DataFrame(cell_rows).to_csv(a.out / "cells.csv", index=False)
    pd.DataFrame(sum_rows).to_csv(a.out / "summary.csv", index=False)
    print(f"\nwrote {a.out}/cells.csv ({len(cell_rows)} nuclei), summary.csv, overlays/")
    if gt_all is not None:
        if eval_rows:
            write_eval(a.out, eval_rows, extra, a)
        else:
            print("no graded cells found for these photos in --cls-csv; evaluation skipped")


if __name__ == "__main__":
    main()
