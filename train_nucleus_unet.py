#!/usr/bin/env python3
"""
train_nucleus_unet.py -- fine-tune the nucleus-segmentation U-Net (ResNet50) on the CRIC nucleus outlines.

Start from the model you already trained on the other dataset (--init dataset-a --ckpt unet_resnet50_nuclei_final.pth),
or from ImageNet / random weights for comparison. Same network as your notebook: smp.Unet('resnet50', classes=1).

What is different from the first notebook
  * Native resolution: random 256 px crops of the 1376x1020 photos, no resizing (the old model squashed whole tiles to 256).
  * Honest labels: only some nuclei per photo are outlined (median 4). make_nucleus_masks.py marks graded cells that have no
    outline as 'ignore'; the loss and the scores skip those pixels, so the model is not punished for finding real nuclei.
  * Honest split: whole STAIN CLUSTERS are held out (--val-clusters / --test-clusters), the same clusters used for the
    classifier, not random crops of the same photo.
  * Scores on the held-out photos use the full image, only on pixels whose truth is known.

Example
  python train_nucleus_unet.py --masks nucleus_masks --image-dir cric-export \\
      --stain-clusters finetune_six_crop192/stain_clusters.csv --cls-csv cric-export/classifications.csv \\
      --init dataset-a --ckpt ../sprint1-mask_segmentation/unet_resnet50_nuclei_final.pth --out nucleus_ft_dataset_a
Compare:  --init imagenet --out nucleus_ft_imagenet      and      --init random --out nucleus_ft_random
Quick trial: add --limit-images 40 --epochs 3 --crops-per-epoch 200
"""
import argparse, json, random, sys, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp

cv2.setNumThreads(1)


# ----------------------------------------------------------------------------- data
def load_data(a):
    masks = Path(a.masks)
    cells = pd.read_csv(masks / "cells.csv", dtype={"photo": str})
    clus = pd.read_csv(a.stain_clusters).set_index("image_filename").stain_cluster
    photos = sorted(set(cells.photo))
    photos = [p for p in photos if p in clus.index and (a.image_dir / p).exists()
              and (masks / "inst" / (Path(p).stem + ".png")).exists()]
    if a.limit_images:
        rng = random.Random(a.seed); photos = sorted(rng.sample(photos, min(a.limit_images, len(photos))))
    ids = lambda s: {int(x) for x in s.split(",") if x.strip() != ""}
    test_c, val_c = ids(a.test_clusters), ids(a.val_clusters)
    if test_c & val_c:
        sys.exit("a cluster cannot be in both --test-clusters and --val-clusters")
    split = {p: ("test" if clus[p] in test_c else "val" if clus[p] in val_c else "train") for p in photos}
    if a.limit_images:                                   # tiny trial: make sure each split has something
        for i, p in enumerate(photos):
            split[p] = ["train", "train", "val", "test"][i % 4]
    data = {"train": [], "val": [], "test": []}
    for p in photos:
        im = cv2.cvtColor(cv2.imread(str(a.image_dir / p)), cv2.COLOR_BGR2RGB)
        inst = cv2.imread(str(masks / "inst" / (Path(p).stem + ".png")), cv2.IMREAD_UNCHANGED)
        ign = cv2.imread(str(masks / "ignore" / (Path(p).stem + ".png")), cv2.IMREAD_GRAYSCALE)
        data[split[p]].append({"photo": p, "img": im, "inst": inst if split[p] != "train" else None,
                               "sem": (inst > 0).astype(np.uint8), "ign": (ign > 0).astype(np.uint8)})
    for k, v in data.items():
        print(f"{k:5s}: {len(v):3d} photos, {sum(int(d['sem'].any()) for d in v)} with outlines")
    if not data["train"] or not data["val"] or not data["test"]:
        sys.exit("one of train/val/test is empty: change --test-clusters / --val-clusters")
    pos = []                                            # every outlined training nucleus: (photo index, x, y)
    idx = {d["photo"]: i for i, d in enumerate(data["train"])}
    for r in cells.itertuples():
        if r.photo in idx:
            pos.append((idx[r.photo], r.cx, r.cy))
    return data, pos, cells, photos, split


class Sampler:
    def __init__(self, train, pos, a, rng):
        self.train, self.pos, self.a, self.rng = train, pos, a, rng

    def one(self):
        a, rng, S = self.a, self.rng, self.a.crop
        if self.pos and rng.random() < a.pos_frac:
            i, cx, cy = self.pos[rng.randrange(len(self.pos))]
            d = self.train[i]; H, W = d["sem"].shape
            x0 = int(cx - rng.uniform(40, S - 40)); y0 = int(cy - rng.uniform(40, S - 40))
        else:
            d = self.train[rng.randrange(len(self.train))]; H, W = d["sem"].shape
            x0, y0 = rng.randrange(0, W - S + 1), rng.randrange(0, H - S + 1)
        x0, y0 = int(np.clip(x0, 0, W - S)), int(np.clip(y0, 0, H - S))
        im, m, g = (d["img"][y0:y0 + S, x0:x0 + S], d["sem"][y0:y0 + S, x0:x0 + S], d["ign"][y0:y0 + S, x0:x0 + S])
        k = rng.randrange(4)                                  # flips / rotations
        im, m, g = np.rot90(im, k), np.rot90(m, k), np.rot90(g, k)
        if rng.random() < 0.5: im, m, g = im[:, ::-1], m[:, ::-1], g[:, ::-1]
        im = im.astype(np.float32)
        if a.color_jitter:                                    # brightness / contrast / per-channel gain (mimics stain shifts)
            im = (im - 128) * rng.uniform(0.8, 1.2) + 128 + rng.uniform(-20, 20)
            im = im * np.array([rng.uniform(0.92, 1.08) for _ in range(3)], np.float32)
        im = np.clip(im, 0, 255) / 255.0
        return (np.ascontiguousarray(im), np.ascontiguousarray(m), np.ascontiguousarray(g))

    def batch(self, n, device, mean, std):
        xs, ms, gs = zip(*[self.one() for _ in range(n)])
        x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).to(device)
        x = (x - mean) / std
        return x, torch.from_numpy(np.stack(ms)).float().unsqueeze(1).to(device), \
            torch.from_numpy(np.stack(gs)).float().unsqueeze(1).to(device)


# ----------------------------------------------------------------------------- model / loss
def build(a, device):
    weights = "imagenet" if a.init == "imagenet" else None
    model = smp.Unet(encoder_name="resnet50", encoder_weights=weights, in_channels=3, classes=1, activation=None)
    if a.init == "dataset-a":
        if not a.ckpt: sys.exit("--ckpt is required with --init dataset-a")
        sd = torch.load(a.ckpt, map_location="cpu")
        sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
        model.load_state_dict(sd)
        print(f"loaded {a.ckpt}")
    return model.to(device)


def masked_loss(logits, target, ign):
    valid = 1.0 - ign
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp_min(1.0)
    p = torch.sigmoid(logits) * valid; t = target * valid
    dice = 1 - (2 * (p * t).sum() + 1.0) / (p.sum() + t.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


@torch.inference_mode()
def predict_full(model, img, device, mean, std, amp):
    H, W = img.shape[:2]
    ph, pw = (-H) % 32, (-W) % 32
    x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
    x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    x = (x - mean) / std
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        lg = model(x)
    return torch.sigmoid(lg.float())[0, 0, :H, :W].cpu().numpy()


def evaluate(model, items, device, mean, std, amp, thr=0.5, detail=False, graded=None):
    model.eval()
    inter = psum = tsum = 0.0
    n_cells = n_hit = 0; ious = []
    pt = {"outlined": [0, 0], "unoutlined": [0, 0]}
    preds = {}
    for d in items:
        prob = predict_full(model, d["img"], device, mean, std, amp)
        pred = (prob > thr).astype(np.uint8)
        valid = 1 - d["ign"]
        inter += float((pred * d["sem"] * valid).sum()); psum += float((pred * valid).sum()); tsum += float((d["sem"] * valid).sum())
        if detail:
            preds[d["photo"]] = pred
            ncomp, lab = cv2.connectedComponents(pred, connectivity=8)
            for k in range(1, int(d["inst"].max()) + 1):
                g = d["inst"] == k
                if not g.any(): continue
                n_cells += 1
                cand = np.unique(lab[g]); cand = cand[cand > 0]
                best = 0.0
                for c in cand:
                    pc = lab == c
                    best = max(best, float((pc & g).sum() / (pc | g).sum()))
                if best >= 0.5: n_hit += 1; ious.append(best)
            if graded is not None and d["photo"] in graded:
                near = cv2.dilate((d["inst"] > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
                grown = cv2.dilate(pred, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                H, W = pred.shape
                for x, y in graded[d["photo"]]:
                    xi, yi = int(round(x)), int(round(y))
                    if not (0 <= xi < W and 0 <= yi < H): continue
                    key = "outlined" if near[yi, xi] else "unoutlined"
                    pt[key][0] += int(grown[yi, xi] > 0); pt[key][1] += 1
    dice = (2 * inter + 1e-7) / (psum + tsum + 1e-7); iou = (inter + 1e-7) / (psum + tsum - inter + 1e-7)
    out = {"dice": float(dice), "iou": float(iou)}
    if detail:
        out.update({"outlined_nuclei": n_cells, "nuclei_found_iou>=0.5": n_hit,
                    "nucleus_recall": n_hit / max(n_cells, 1), "mean_iou_of_found": float(np.mean(ious)) if ious else float("nan"),
                    "graded_point_hit_outlined": pt["outlined"][0] / max(pt["outlined"][1], 1),
                    "graded_point_hit_unoutlined": pt["unoutlined"][0] / max(pt["unoutlined"][1], 1),
                    "n_points_outlined": pt["outlined"][1], "n_points_unoutlined": pt["unoutlined"][1]})
        return out, preds
    return out


def save_previews(items, preds, out_dir, n=6):
    out_dir.mkdir(parents=True, exist_ok=True)
    for d in items[:n]:
        im = cv2.cvtColor(d["img"], cv2.COLOR_RGB2BGR)
        a = im.copy(); a[d["ign"] > 0] = (0.55 * a[d["ign"] > 0] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
        c, _ = cv2.findContours(d["sem"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(a, c, -1, (0, 255, 0), 2)
        b = im.copy()
        c, _ = cv2.findContours(preds[d["photo"]], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(b, c, -1, (255, 128, 0), 2)
        row = np.concatenate([im, a, b], axis=1)
        row = cv2.resize(row, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{Path(d['photo']).stem}.jpg"), row)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", required=True, type=Path)
    ap.add_argument("--image-dir", required=True, type=Path)
    ap.add_argument("--stain-clusters", required=True, type=Path, help="stain_clusters.csv written by the classifier scripts")
    ap.add_argument("--cls-csv", type=Path, help="graded cells; enables the 'graded point hit' scores")
    ap.add_argument("--test-clusters", default="3,6", help="stain clusters held out for the final test")
    ap.add_argument("--val-clusters", default="5", help="stain clusters held out to pick the best epoch")
    ap.add_argument("--init", default="dataset-a", choices=["dataset-a", "imagenet", "random"])
    ap.add_argument("--ckpt", type=Path, help="unet_resnet50_nuclei_final.pth (needed for --init dataset-a)")
    ap.add_argument("--out", type=Path, default=Path("nucleus_ft"))
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--freeze-epochs", type=int, default=3, help="epochs with the encoder frozen first")
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--crops-per-epoch", type=int, default=2000)
    ap.add_argument("--pos-frac", type=float, default=0.7, help="share of crops centred near an outlined nucleus")
    ap.add_argument("--no-color-jitter", dest="color_jitter", action="store_false")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="")
    a = ap.parse_args()
    if a.crop % 32: sys.exit("--crop must be divisible by 32")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu")); amp = device.type == "cuda"
    print("device:", device)
    a.out.mkdir(parents=True, exist_ok=True)

    data, pos, cells, photos, split = load_data(a)
    graded = None
    if a.cls_csv:
        c = pd.read_csv(a.cls_csv, dtype={"image_filename": str}).rename(columns={"nucleus_x": "x", "nucleus_y": "y"})
        c["x"] = pd.to_numeric(c["x"], errors="coerce"); c["y"] = pd.to_numeric(c["y"], errors="coerce")
        graded = {k: g[["x", "y"]].dropna().to_numpy() for k, g in c.groupby("image_filename")}
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    model = build(a, device)
    sampler = Sampler(data["train"], pos, a, random.Random(a.seed))
    hist = []

    def log_eval(tag):
        v = evaluate(model, data["val"], device, mean, std, amp)
        return v

    if a.init == "dataset-a":
        z = evaluate(model, data["test"], device, mean, std, amp, detail=True, graded=graded)[0]
        print(f"BEFORE fine-tuning (old model applied as-is to CRIC test photos): Dice {z['dice']:.3f} | IoU {z['iou']:.3f} | "
              f"nucleus recall {z['nucleus_recall']:.3f}")
        json.dump(z, open(a.out / "zero_shot_test.json", "w"), indent=1)
        v0 = log_eval("val"); hist.append({"epoch": 0, "stage": "none", "train_loss": float("nan"), "val_dice": v0["dice"], "val_iou": v0["iou"]})

    def set_enc(train):
        for p in model.encoder.parameters(): p.requires_grad = train

    best, best_ep, bad = -1.0, 0, 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler(enabled=amp)
    opt = sched = None
    n_full = max(a.epochs - a.freeze_epochs, 1)
    steps = max(a.crops_per_epoch // a.batch, 1)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        stage = "head" if ep <= a.freeze_epochs else "full"
        if ep == 1 or ep == a.freeze_epochs + 1:
            set_enc(stage == "full")
            params = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=a.lr_head if stage == "head" else a.lr, weight_decay=a.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(a.freeze_epochs * steps if stage == "head" else n_full * steps))
        model.train()
        if stage == "head": model.encoder.eval()
        tot = 0.0
        for _ in range(steps):
            x, y, g = sampler.batch(a.batch, device, mean, std)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                lg = model(x)
            loss = masked_loss(lg.float(), y, g)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        v = log_eval("val")
        hist.append({"epoch": ep, "stage": stage, "train_loss": tot / steps, "val_dice": v["dice"], "val_iou": v["iou"]})
        flag = ""
        if v["dice"] > best:
            best, best_ep, bad = v["dice"], ep, 0
            torch.save(model.state_dict(), a.out / "unet_resnet50_cric_nuclei.pth"); flag = " *"
        else:
            bad += 1
        print(f"epoch {ep:2d}/{a.epochs} [{stage}] loss {tot / steps:.3f} | val Dice {v['dice']:.3f} IoU {v['iou']:.3f}{flag} | {time.time() - t0:.0f}s")
        pd.DataFrame(hist).to_csv(a.out / "history.csv", index=False)
        if bad >= a.patience and ep > a.freeze_epochs:
            print(f"early stop (no val gain for {a.patience} epochs)"); break

    model.load_state_dict(torch.load(a.out / "unet_resnet50_cric_nuclei.pth", map_location=device))
    res, preds = evaluate(model, data["test"], device, mean, std, amp, detail=True, graded=graded)
    res.update({"init": a.init, "best_epoch": best_ep, "best_val_dice": best, "test_clusters": a.test_clusters,
                "val_clusters": a.val_clusters, "n_test_photos": len(data["test"])})
    json.dump(res, open(a.out / "metrics.json", "w"), indent=1)
    save_previews(data["test"], preds, a.out / "previews")
    print(f"\n=== TEST (held-out stain clusters {a.test_clusters}, {len(data['test'])} photos, known-truth pixels only) ===")
    print(f"Dice {res['dice']:.3f} | IoU {res['iou']:.3f} | outlined nuclei found (IoU>=0.5): {res['nuclei_found_iou>=0.5']}/{res['outlined_nuclei']} "
          f"= {res['nucleus_recall']:.3f} | mean IoU of those {res['mean_iou_of_found']:.3f}")
    if graded is not None:
        print(f"graded cells whose point lands on a predicted nucleus: outlined {res['graded_point_hit_outlined']:.3f} (n={res['n_points_outlined']}) | "
              f"NOT outlined {res['graded_point_hit_unoutlined']:.3f} (n={res['n_points_unoutlined']})")
    if a.init == "dataset-a":
        print(f"before fine-tuning: Dice {z['dice']:.3f} | nucleus recall {z['nucleus_recall']:.3f}")
    print(f"best epoch {best_ep} (val Dice {best:.3f}); files in {a.out}/ : unet_resnet50_cric_nuclei.pth, metrics.json, history.csv, previews/")


if __name__ == "__main__":
    main()
