#!/usr/bin/env python3
"""
finetune_classifier.py -- fine-tune a ResNet50 cell classifier on CRIC, validated with
STAIN-CLUSTER cross-validation (whole groups of similarly stained images are held out).

Why this exists: the frozen-embedding study (compare_embeddings.py) gave a kNN baseline of
macro-F1 ~0.47 with stain clusters held out. This script asks whether training the network
end to end beats that, starting from  --init unet  (your nucleus-segmentation encoder),
--init imagenet, or --init random.

Pipeline
  1. Crop a (crop + 2*margin)-pixel window around every labeled cell once and cache it (uint8 .npy).
  2. Group images into stain clusters (or reuse the clusters from an earlier run via --baseline-dir).
  3. For each fold: train on the other clusters, predict the held-out clusters.
       - random crop inside the window (translation jitter), random flips / 90-degree turns
       - colour jitter + "stain mixing" (blend per-channel colour statistics between cells in a batch)
       - class-weighted (inverse-sqrt frequency) SORD soft-ordinal loss by default; --loss ce restores
         cross-entropy with light label smoothing (the setup of the original five-class run, whose class names were shifted; its 0.623 is not comparable to six-class scores)
       - stage 1: encoder frozen, train the head;  stage 2: unfreeze, small LR on the encoder, cosine decay
       - the LAST epoch is evaluated; nothing is selected on the held-out fold
  4. Pool all out-of-fold predictions and report macro-F1, per-class recall/precision,
     high-grade (HSIL+SCC) vs rest, with an image-level bootstrap interval.
  5. If --baseline-dir is given, print the matching frozen-kNN row for comparison.

Example (same folders as before):
  python finetune_classifier.py \
      --classifications ~/JupyterNotebooks/cric-export/classifications.csv \
      --image-dir ~/JupyterNotebooks/cric-export \
      --ckpt ~/JupyterNotebooks/P1_CS470-CervicalCellSegmentation/unet_resnet50_nuclei_final.pth \
      --baseline-dir embedding_results_full \
      --out finetune_unet_crop192

Quick trial:  add  --limit-images 60 --folds 2 --epochs 4 --only-fold 0
Compare initialisations: run again with  --init imagenet --out finetune_imagenet_crop192
Needs compare_embeddings.py in the same folder.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_embeddings as ce  # noqa: E402  (load_cells, stain_clusters, build_encoder, macro_f1, ...)

C, CLASSES = ce.C, ce.CLASSES


# --------------------------------------------------------------------------- cached windows
def extract_windows(df, image_dir, win, path):
    """Cache a win x win RGB window (uint8) around every cell, aligned with df rows."""
    key = ce.df_hash(df) + f"_win{win}"
    meta = path.with_suffix(".key")
    if path.exists() and meta.exists() and meta.read_text() == key:
        print(f"using cached windows: {path}")
        return np.load(path, mmap_mode="r")
    assert win % 2 == 0, "window size must be even"
    print(f"extracting {len(df)} windows of {win}x{win} -> {path} ({len(df) * win * win * 3 / 1e9:.2f} GB)")
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(df), win, win, 3))
    pad, i0 = win // 2, 0
    for fname, g in df.groupby("image_filename", sort=False):
        bgr = cv2.imread(str(image_dir / fname))
        if bgr is None:
            raise IOError(f"could not read {image_dir / fname}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        for j, (x, y) in enumerate(zip(g.x.values, g.y.values)):
            cx = int(np.clip(round(x) - 1, 0, w - 1))  # csv coordinates are 1-based
            cy = int(np.clip(round(y) - 1, 0, h - 1))
            arr[i0 + j] = padded[cy:cy + win, cx:cx + win]
        i0 += len(g)
    assert i0 == len(df)
    arr.flush()
    meta.write_text(key)
    return np.load(path, mmap_mode="r")


# --------------------------------------------------------------------------- folds
def make_folds(cluster_ids, n_folds):
    """Assign whole stain clusters to folds (largest cluster first into the lightest fold)."""
    clusters = np.unique(cluster_ids)
    sizes = {c: int((cluster_ids == c).sum()) for c in clusters}
    n_folds = max(2, min(n_folds, len(clusters)))
    load, fold_of = np.zeros(n_folds), {}
    for c in sorted(clusters, key=lambda c: -sizes[c]):
        f = int(load.argmin())
        fold_of[c] = f
        load[f] += sizes[c]
    return np.array([fold_of[c] for c in cluster_ids]), n_folds


# --------------------------------------------------------------------------- batches + augmentation
def get_batch(arr, idx, crop, margin, train, rng):
    out = np.empty((len(idx), crop, crop, 3), np.uint8)
    for j, i in enumerate(idx):
        if train:
            oy, ox = rng.integers(0, 2 * margin + 1, 2)
        else:
            oy = ox = margin
        t = arr[i, oy:oy + crop, ox:ox + crop]
        if train:
            t = np.rot90(t, int(rng.integers(4)))
            if rng.random() < 0.5:
                t = t[:, ::-1]
        out[j] = t
    return torch.from_numpy(out)


def to_input(batch_u8, device, mean, std, train, color_jitter, stain_mix):
    x = batch_u8.to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if train:
        B = x.shape[0]
        if color_jitter:
            gain = 1 + (torch.rand(B, 3, 1, 1, device=device) * 2 - 1) * 0.20
            off = (torch.rand(B, 3, 1, 1, device=device) * 2 - 1) * 0.06
            bright = 1 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * 0.15
            x = (x * gain + off) * bright
        if stain_mix > 0 and B > 1:
            # MixStyle-like: move a cell's per-channel colour statistics part-way toward another cell's
            mu = x.mean((2, 3), keepdim=True)
            sd = x.std((2, 3), keepdim=True) + 1e-5
            perm = torch.randperm(B, device=device)
            lam = torch.rand(B, 1, 1, 1, device=device)
            use = (torch.rand(B, 1, 1, 1, device=device) < stain_mix).float()
            mu2 = lam * mu + (1 - lam) * mu[perm]
            sd2 = lam * sd + (1 - lam) * sd[perm]
            x = use * ((x - mu) / sd * sd2 + mu2) + (1 - use) * x
        x = x.clamp(0, 1)
    return (x - mean) / std


# --------------------------------------------------------------------------- model
class CellClassifier(nn.Module):
    def __init__(self, init, ckpt, dropout):
        super().__init__()
        self.encoder = ce.build_encoder(init, ckpt)  # ResNet50 encoder from smp.Unet
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2048, C)

    def forward(self, x):
        return self.fc(self.drop(self.encoder(x)[-1].mean((2, 3))))


class SordLoss(nn.Module):
    """Soft ordinal labels (Diaz & Marathe, 2019): the target spreads over neighbouring grades,
    q_j ~ exp(-alpha*|j-y|), so a guess 3 grades off is penalised more than one 1 grade off.
    Class weights are applied per sample (weighted mean), as in nn.CrossEntropyLoss."""

    def __init__(self, class_w, alpha, device):
        super().__init__()
        self.w = class_w
        d = torch.arange(C, device=device)
        q = torch.exp(-alpha * (d[:, None] - d[None, :]).abs().float())
        self.q = q / q.sum(1, keepdim=True)

    def forward(self, logits, y):
        logp = torch.log_softmax(logits.float(), 1)
        wy = self.w[y]
        return (wy * -(self.q[y] * logp).sum(1)).sum() / wy.sum().clamp_min(1e-8)


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except Exception:
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.inference_mode()
def predict(model, arr, idx, a, device, mean, std, use_amp):
    model.eval()
    out = []
    for s in range(0, len(idx), a.batch):
        x = to_input(get_batch(arr, idx[s:s + a.batch], a.crop, a.margin, False, None),
                     device, mean, std, False, False, 0)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        out.append(torch.softmax(logits.float(), 1).cpu().numpy())
    return np.concatenate(out)


def train_model(arr, y, train_idx, a, device, mean, std, tag, monitor=None):
    """Train one model on train_idx. monitor=(test_idx) logs held-out macro-F1 per epoch (never used to select)."""
    use_amp = device.type == "cuda"
    model = CellClassifier(a.init, a.ckpt, a.dropout).to(device)
    counts = np.bincount(y[train_idx], minlength=C)
    w = (counts.sum() / (C * np.maximum(counts, 1))) ** 0.5
    w[counts == 0] = 0.0
    wt = torch.tensor(w, dtype=torch.float32, device=device)
    if a.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=wt, label_smoothing=a.label_smoothing)
    else:
        criterion = SordLoss(wt, a.sord_alpha, device)
    scaler = make_scaler(use_amp)
    rng = np.random.default_rng(a.seed)
    steps = max(1, len(train_idx) // a.batch)
    history, opt, sched = [], None, None
    t0 = time.time()
    for ep in range(a.epochs):
        frozen = ep < a.freeze_epochs
        if opt is None or ep == a.freeze_epochs:
            for p in model.encoder.parameters():
                p.requires_grad = not frozen
            groups = ([{"params": model.fc.parameters(), "lr": a.lr_head}] if frozen else
                      [{"params": model.encoder.parameters(), "lr": a.lr_enc},
                       {"params": model.fc.parameters(), "lr": a.lr_head}])
            opt = torch.optim.AdamW(groups, weight_decay=a.weight_decay)
            if not frozen:
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=(a.epochs - a.freeze_epochs) * steps, eta_min=1e-6)
        model.train()
        if frozen:
            model.encoder.eval()  # keep BatchNorm statistics fixed while the encoder is frozen
        order = rng.permutation(train_idx)
        loss_sum = 0.0
        for b in range(steps):
            idx = order[b * a.batch:(b + 1) * a.batch]
            x = to_input(get_batch(arr, idx, a.crop, a.margin, True, rng), device, mean, std,
                         True, not a.no_color_jitter, a.stain_mix)
            yt = torch.from_numpy(y[idx]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), yt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            loss_sum += loss.item()
        row = {"epoch": ep + 1, "stage": "head" if frozen else "full", "train_loss": loss_sum / steps}
        if monitor is not None:
            pr = predict(model, arr, monitor, a, device, mean, std, use_amp).argmax(1)
            row["heldout_macroF1"] = float(ce.macro_f1(y[monitor], pr)[0])
        history.append(row)
        msg = " | ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items())
        print(f"  [{tag}] {msg} | {time.time() - t0:.0f}s", flush=True)
    return model, history, use_amp


# --------------------------------------------------------------------------- metrics
def summarize(y, pred, img_groups, n_boot, seed):
    f1, rec, cm, present = ce.macro_f1(y, pred)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    hi = [CLASSES.index("HSIL"), CLASSES.index("SCC")]
    lo = [i for i, c in enumerate(CLASSES) if c not in ("HSIL", "SCC")]     # NILM, ASC-US, LSIL, ASC-H
    ah, hs = CLASSES.index("ASC-H"), CLASSES.index("HSIL")
    tp, fn, fp = cm[np.ix_(hi, hi)].sum(), cm[np.ix_(hi, lo)].sum(), cm[np.ix_(lo, hi)].sum()
    lo_ci, hi_ci = ce.bootstrap_ci(y, pred, img_groups, n_boot, seed) if n_boot else (np.nan, np.nan)
    m = {"n_cells": int(len(y)), "accuracy": float((pred == y).mean()), "macro_F1": float(f1),
         "macro_F1_CI_lo": float(lo_ci), "macro_F1_CI_hi": float(hi_ci),
         "balanced_acc": float(rec[present].mean()),
         "risk_acc_low_vs_high": float((ce.HIGH_RISK[pred] == ce.HIGH_RISK[y]).mean()),
         "ordinal_MAE": float(np.abs(pred - y).mean()),
         "highgrade_recall(HSIL+SCC vs rest)": float(tp / max(tp + fn, 1)),
         "highgrade_precision": float(tp / max(tp + fp, 1)),
         "HSIL_to_SCC": float(cm[hi[0], hi[1]] / max(cm[hi[0]].sum(), 1)),
         "SCC_to_HSIL": float(cm[hi[1], hi[0]] / max(cm[hi[1]].sum(), 1)),
         "ASCH_to_HSIL": float(cm[ah, hs] / max(cm[ah].sum(), 1)),      # the pair that was mislabelled HSIL/SCC before the fix
         "HSIL_to_ASCH": float(cm[hs, ah] / max(cm[hs].sum(), 1))}
    for i, c in enumerate(CLASSES):
        m[f"recall_{c}"] = float(rec[i]) if present[i] else float("nan")
        m[f"precision_{c}"] = float(prec[i])
    return m, cm


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classifications", required=True, type=Path)
    ap.add_argument("--image-dir", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, help="unet_resnet50_nuclei_final.pth (needed for --init unet)")
    ap.add_argument("--init", default="unet", choices=["unet", "imagenet", "random"])
    ap.add_argument("--out", type=Path, default=Path("finetune_results"))
    ap.add_argument("--baseline-dir", type=Path, help="earlier compare_embeddings output: reuse its stain clusters "
                                                         "and print the matching kNN row")
    ap.add_argument("--crop", type=int, default=192)
    ap.add_argument("--margin", type=int, default=0, help="extra pixels each side for translation jitter (0 = crop//8)")
    ap.add_argument("--folds", type=int, default=8, help="stain-cluster folds (8 = one cluster per fold, leave-one-cluster-out)")
    ap.add_argument("--stain-clusters", type=int, default=8)
    ap.add_argument("--only-fold", type=int, default=-1, help="run just this fold (quick trial)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--loss", default="sord", choices=["sord", "ce"],
                    help="sord = soft ordinal labels (default; best in compare_ordinal_losses.py, 4 seeds); "
                         "ce = class-weighted cross-entropy with --label-smoothing (the original five-class setup)")
    ap.add_argument("--sord-alpha", type=float, default=2.0, help="SORD sharpness: target q_j ~ exp(-alpha*|j-y|)")
    ap.add_argument("--label-smoothing", type=float, default=0.05, help="only used with --loss ce")
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--stain-mix", type=float, default=0.5, help="probability of stain mixing per cell (0 = off)")
    ap.add_argument("--no-color-jitter", action="store_true")
    ap.add_argument("--no-monitor", action="store_true", help="skip per-epoch held-out evaluation (faster)")
    ap.add_argument("--train-final", action="store_true", help="after CV, train on ALL cells and save classifier_final.pth")
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.margin = a.margin or a.crop // 8
    if a.init == "unet" and not a.ckpt:
        sys.exit("--ckpt is required with --init unet")

    device = (torch.device(a.device) if a.device != "auto" else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("mps") if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else
              torch.device("cpu"))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    print("device:", device)
    mean = torch.tensor(ce.MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(ce.STD, device=device).view(1, 3, 1, 1)

    df = ce.load_cells(a.classifications, a.image_dir, a.limit_images, a.seed)
    y, img_groups = df.y_idx.values, df.group.values

    # stain clusters: reuse the earlier run's clusters if available, otherwise compute them
    cluster_ids = None
    if a.baseline_dir and (a.baseline_dir / "stain_clusters.csv").exists():
        mp = pd.read_csv(a.baseline_dir / "stain_clusters.csv").set_index("image_filename").stain_cluster
        if set(df.image_filename) <= set(mp.index):
            cluster_ids = df.image_filename.map(mp).values.astype(int)
            print(f"reusing stain clusters from {a.baseline_dir / 'stain_clusters.csv'}")
        else:
            print("baseline stain_clusters.csv does not cover these images; recomputing clusters")
    if cluster_ids is None:
        cluster_ids = ce.stain_clusters(df, a.image_dir, a.stain_clusters, a.seed, a.out)
    fold_of_cell, n_folds = make_folds(cluster_ids, a.folds)
    print("folds (stain clusters held out):", {f: sorted(int(c) for c in set(cluster_ids[fold_of_cell == f])) for f in range(n_folds)})

    arr = extract_windows(df, a.image_dir, a.crop + 2 * a.margin, a.out / f"windows_{a.crop + 2 * a.margin}.npy")

    oof = np.full((len(df), C), np.nan, np.float32)
    all_hist, per_fold = [], []
    folds_to_run = range(n_folds) if a.only_fold < 0 else [a.only_fold]
    for f in folds_to_run:
        test_idx = np.where(fold_of_cell == f)[0]
        train_idx = np.where(fold_of_cell != f)[0]
        print(f"\n=== fold {f + 1}/{n_folds}: train {len(train_idx)} cells, hold out {len(test_idx)} cells "
              f"(clusters {sorted(int(c) for c in set(cluster_ids[test_idx]))}) ===")
        model, hist, use_amp = train_model(arr, y, train_idx, a, device, mean, std, f"fold {f}",
                                           None if a.no_monitor else test_idx)
        probs = predict(model, arr, test_idx, a, device, mean, std, use_amp)
        oof[test_idx] = probs
        for h in hist:
            all_hist.append({"fold": f, **h})
        m, _ = summarize(y[test_idx], probs.argmax(1), img_groups[test_idx], 0, a.seed)
        per_fold.append({"fold": f, "clusters": " ".join(str(int(c)) for c in sorted(set(cluster_ids[test_idx]))), **m})
        print(f"  fold {f}: macro-F1 {m['macro_F1']:.3f} | acc {m['accuracy']:.3f} | "
              f"HSIL recall {m['recall_HSIL']:.3f} | SCC recall {m['recall_SCC']:.3f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    done = ~np.isnan(oof[:, 0])
    pred = oof[done].argmax(1)
    metrics, cm = summarize(y[done], pred, img_groups[done], a.bootstrap, a.seed)
    pd.DataFrame(all_hist).to_csv(a.out / "history.csv", index=False)
    pd.DataFrame(per_fold).to_csv(a.out / "per_fold.csv", index=False)
    pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]).to_csv(a.out / "confusion.csv")
    out_df = df.loc[done, ["image_filename", "x", "y", "label"]].copy()
    out_df["pred"] = [CLASSES[i] for i in pred]
    out_df["fold"] = fold_of_cell[done]
    out_df["stain_cluster"] = cluster_ids[done]
    for i, c in enumerate(CLASSES):
        out_df[f"p_{c}"] = oof[done][:, i]
    out_df.to_csv(a.out / "oof_predictions.csv", index=False)
    json.dump({"config": {k: str(v) for k, v in vars(a).items()}, "metrics": metrics}, open(a.out / "metrics.json", "w"), indent=2)

    print(f"\n=== pooled out-of-fold results ({int(done.sum())} cells, init={a.init}, crop={a.crop}, {n_folds} stain folds) ===")
    print(f"macro-F1 {metrics['macro_F1']:.3f}  (95% CI {metrics['macro_F1_CI_lo']:.3f}-{metrics['macro_F1_CI_hi']:.3f}, resampling images)")
    print(f"accuracy {metrics['accuracy']:.3f} | balanced acc {metrics['balanced_acc']:.3f} | "
          f"low-vs-high risk acc {metrics['risk_acc_low_vs_high']:.3f} | ordinal MAE {metrics['ordinal_MAE']:.3f}")
    print("per-class recall / precision:  " + "  ".join(
        f"{c} {metrics[f'recall_{c}']:.2f}/{metrics[f'precision_{c}']:.2f}" for c in CLASSES))
    print(f"HSIL+SCC vs rest: recall {metrics['highgrade_recall(HSIL+SCC vs rest)']:.3f}, "
          f"precision {metrics['highgrade_precision']:.3f} | HSIL->SCC {metrics['HSIL_to_SCC']:.2f}, SCC->HSIL {metrics['SCC_to_HSIL']:.2f} | "
          f"ASC-H->HSIL {metrics['ASCH_to_HSIL']:.2f}, HSIL->ASC-H {metrics['HSIL_to_ASCH']:.2f}")
    print("\nconfusion matrix (rows = true):")
    print(pd.read_csv(a.out / "confusion.csv", index_col=0).to_string())

    cj = a.baseline_dir / "classes.json" if a.baseline_dir else None
    if a.baseline_dir and (a.baseline_dir / "results.csv").exists() and not (cj and cj.exists() and json.loads(cj.read_text()) == CLASSES):
        print("\n(kNN baseline comparison skipped: --baseline-dir was not made with these classes. "
              "Rerun compare_embeddings.py with the corrected labels, or ignore.)")
    elif a.baseline_dir and (a.baseline_dir / "results.csv").exists():
        r = pd.read_csv(a.baseline_dir / "results.csv")
        r = r[(r.get("holdout", "stain") == "stain") & (r.encoder == a.init) & (r.crop == a.crop) & (r.color == "raw")]
        if len(r):
            r = r.iloc[0]
            print(f"\n--- frozen-embedding kNN baseline, same encoder/crop, stain holdout ---")
            print(f"kNN macro-F1 {r['primary_macroF1']:.3f} | HSIL recall {r['recall_HSIL']:.3f} | SCC recall {r['recall_SCC']:.3f} | "
                  f"low-vs-high acc {r['risk_acc(low vs high)']:.3f}")
            print(f"fine-tuned minus kNN: macro-F1 {metrics['macro_F1'] - r['primary_macroF1']:+.3f} | "
                  f"HSIL recall {metrics['recall_HSIL'] - r['recall_HSIL']:+.3f}")
            if n_folds != 8 or a.only_fold >= 0:
                print("(note: the kNN baseline held out ONE cluster at a time; with fewer folds or a single fold "
                      "this comparison is not like-for-like)")

    if a.train_final:
        print("\n=== training final model on all cells ===")
        a.only_fold = -1
        model, _, _ = train_model(arr, y, np.arange(len(df)), a, device, mean, std, "final", None)
        torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "crop": a.crop, "init": a.init,
                    "mean": ce.MEAN.tolist(), "std": ce.STD.tolist()}, a.out / "classifier_final.pth")
        print(f"saved {a.out / 'classifier_final.pth'}")
    print(f"\noutputs in {a.out}/ : metrics.json, per_fold.csv, history.csv, confusion.csv, oof_predictions.csv")


if __name__ == "__main__":
    main()
