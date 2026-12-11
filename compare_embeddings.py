#!/usr/bin/env python3
"""
compare_embeddings.py -- which frozen encoder gives the best cell embeddings for CRIC?

For every labeled cell in classifications.csv this script
  1. crops a native-resolution window centred on (nucleus_x, nucleus_y),
  2. embeds the crop with each candidate encoder (global-average-pooled ResNet50 features),
  3. scores a leave-one-IMAGE-out nearest-neighbour classifier: every cell is classified by
     its most similar cells taken only from OTHER images, and the predicted Bethesda class
     is compared with the real one.

Candidate encoders (all ResNet50, all taken from smp.Unet exactly as in your notebook):
  imagenet : ImageNet-pretrained weights, no nucleus training          (baseline)
  unet     : the encoder inside your fine-tuned unet_resnet50_nuclei_final.pth
  random   : random weights                                            (sanity floor)

Each encoder is run in two colour modes, because the stains in CRIC vary a lot between images:
  raw  : ImageNet mean/std normalisation (what the notebook used)
  norm : per-image, per-channel standardisation (crude stain/colour-cast removal)

Example
  python compare_embeddings.py \
      --classifications classifications.csv \
      --image-dir /path/to/CRIC/images \
      --ckpt unet_resnet50_nuclei_final.pth \
      --out embedding_results

Quick trial on a subset first:  add  --limit-images 40

Leakage check (no slide/patient IDs exist, so images are grouped by stain instead):
  add  --holdout image,stain  [--stain-clusters 8]
  'stain' hides every image in the query's stain cluster, not just its own image.
Needs: torch, segmentation-models-pytorch, opencv-python-headless, numpy, pandas.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

# Bethesda order, low -> high risk. CRIC has SIX grades: NILM (healthy) up to SCC (cancer).
# CRIC_CLASSES=five drops NILM (abnormal cells only) -- only useful as an ablation ("does adding healthy cells help?").
CLASSES = ["NILM", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"]
_MODE = os.environ.get("CRIC_CLASSES", "six").strip().lower()
if _MODE == "five":
    CLASSES = CLASSES[1:]
elif _MODE != "six":
    sys.exit(f"CRIC_CLASSES must be 'six' or 'five', got {_MODE!r}")
C = len(CLASSES)
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
# Coarse grouping used only for the "risk_acc" metric (my grouping: ASC-H means "cannot exclude HSIL").
HIGH_RISK = np.array([c in {"ASC-H", "HSIL", "SCC"} for c in CLASSES])

try:
    _p = smp.encoders.get_preprocessing_params("resnet50", pretrained="imagenet")
    MEAN, STD = np.array(_p["mean"], np.float32), np.array(_p["std"], np.float32)
except Exception:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------- data
def load_cells(csv_path, image_dir, limit_images, seed):
    df = pd.read_csv(csv_path, dtype={"image_filename": str})
    df = df.rename(columns={"nucleus_x": "x", "nucleus_y": "y", "bethesda_system": "label"})
    df = df[["image_filename", "x", "y", "label"]]
    n0 = len(df)
    labels = set(df.label.dropna().astype(str).unique())
    if "undefined" in labels or (_MODE == "six" and "NILM" not in labels):
        sys.exit(f"{csv_path} still has the OLD, one-step-shifted CRIC grade names (found labels {sorted(labels)}).\n"
                 "Run  python fix_cric_labels.py <that file>  and use the .fixed.csv it writes.")
    df = df[df.label.isin(CLASSES)].copy()
    print(f"classes: {', '.join(CLASSES)}")
    print(f"cells in csv: {n0} | dropped (label not in the class list): {n0 - len(df)} | kept: {len(df)}")
    df["x"] = pd.to_numeric(df["x"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["x", "y"])

    present = {f: (image_dir / f).exists() for f in df.image_filename.unique()}
    missing = [f for f, ok in present.items() if not ok]
    if missing:
        print(f"WARNING: {len(missing)} images listed in the csv were not found in {image_dir} "
              f"(e.g. {missing[:3]}); their cells are skipped.")
    df = df[df.image_filename.map(present)]

    if limit_images:
        rng = np.random.default_rng(seed)
        files = sorted(df.image_filename.unique())
        keep = set(rng.choice(files, size=min(limit_images, len(files)), replace=False))
        df = df[df.image_filename.isin(keep)]

    df = df.sort_values("image_filename", kind="stable").reset_index(drop=True)
    df["y_idx"] = df.label.map(CLASS_IDX).astype(int)
    df["group"] = pd.factorize(df.image_filename)[0]
    if df.group.nunique() < 2:
        sys.exit("Need at least 2 images for leave-one-image-out evaluation.")
    print(f"using {len(df)} cells from {df.group.nunique()} images")
    print(df.label.value_counts().reindex(CLASSES, fill_value=0).to_string())
    return df


def df_hash(df):
    s = "\n".join(f"{f},{x},{y}" for f, x, y in zip(df.image_filename, df.x, df.y))
    return hashlib.md5(s.encode()).hexdigest()


# --------------------------------------------------------------------------- encoders
def build_encoder(kind, ckpt):
    kw = dict(encoder_name="resnet50", in_channels=3, classes=1, activation=None)
    if kind == "imagenet":
        model = smp.Unet(encoder_weights="imagenet", **kw)
    elif kind == "random":
        torch.manual_seed(0)
        model = smp.Unet(encoder_weights=None, **kw)
    elif kind == "unet":
        if not ckpt:
            raise ValueError("--ckpt is required for the 'unet' encoder")
        model = smp.Unet(encoder_weights=None, **kw)
        sd = torch.load(ckpt, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k.removeprefix("module."): v for k, v in sd.items()}
        model.load_state_dict(sd)  # strict: fails loudly if the architecture differs
    else:
        raise ValueError(kind)
    return model.encoder.eval()


# --------------------------------------------------------------------------- crops + embedding
def prep_image(path, color):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise IOError(f"could not read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if color == "raw":
        return (rgb - MEAN) / STD
    m = rgb.mean((0, 1), keepdims=True)
    s = rgb.std((0, 1), keepdims=True) + 1e-6
    return (rgb - m) / s


def crops_for_image(img, xs, ys, crop, input_size):
    h, w = img.shape[:2]
    pad = crop // 2
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    out = np.empty((len(xs), input_size, input_size, 3), np.float32)
    for i, (x, y) in enumerate(zip(xs, ys)):
        cx = int(np.clip(round(x) - 1, 0, w - 1))  # csv coordinates are 1-based
        cy = int(np.clip(round(y) - 1, 0, h - 1))
        win = padded[cy:cy + crop, cx:cx + crop]  # centred on (cx, cy) in original coordinates
        if input_size != crop:
            win = cv2.resize(win, (input_size, input_size), interpolation=cv2.INTER_AREA)
        out[i] = win
    return out


@torch.inference_mode()
def embed_all(df, image_dir, crop, input_size, color, encoders, batch, device):
    outs = {k: [] for k in encoders}
    pending = []
    n_pending = 0
    done = 0
    t0 = time.time()

    def run(arr):
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device)
        for k, enc in encoders.items():
            feat = enc(x)[-1].mean((2, 3))  # deepest feature map -> global average pool
            outs[k].append(feat.float().cpu().numpy())

    groups = df.groupby("image_filename", sort=False)
    n_img = groups.ngroups
    for gi, (fname, g) in enumerate(groups):
        img = prep_image(image_dir / fname, color)
        pending.append(crops_for_image(img, g.x.values, g.y.values, crop, input_size))
        n_pending += len(g)
        while n_pending >= batch:
            arr = np.concatenate(pending)
            run(arr[:batch])
            rest = arr[batch:]
            pending, n_pending = ([rest] if len(rest) else []), len(rest)
        done += len(g)
        if (gi + 1) % 25 == 0 or gi + 1 == n_img:
            print(f"    image {gi + 1}/{n_img} | {done / (time.time() - t0):.0f} cells/s", flush=True)
    if n_pending:
        run(np.concatenate(pending))
    return {k: np.concatenate(v) for k, v in outs.items()}


# --------------------------------------------------------------------------- stain clusters
def stain_descriptor(path):
    """Colour statistics of a whole image (CIELAB), computed on a 4x downsample.
    15 numbers: mean/std/5th/50th/95th percentile of L, a, b  +  3 numbers: mean L, a, b of the non-white pixels."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise IOError(f"could not read {path}")
    small = cv2.resize(bgr, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    feats = []
    for ch in range(3):
        v = lab[:, ch]
        feats += [v.mean(), v.std(), *np.percentile(v, [5, 50, 95])]
    fg = lab[lab[:, 0] < 90]  # not near-white background
    feats += list((fg if len(fg) else lab).mean(0))
    return np.array(feats, np.float64)


def kmeans(X, k, seed, n_init=20, iters=100):
    rng = np.random.default_rng(seed)
    best, best_inertia = None, np.inf
    for _ in range(n_init):
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, k):  # k-means++ initialisation
            d2 = np.min(((X[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(X[rng.choice(len(X), p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(len(X))])
        centers = np.array(centers)
        for _ in range(iters):
            lab = ((X[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
            new = np.array([X[lab == j].mean(0) if (lab == j).any() else centers[j] for j in range(k)])
            if np.allclose(new, centers):
                break
            centers = new
        inertia = ((X - centers[lab]) ** 2).sum()
        if inertia < best_inertia:
            best, best_inertia = lab.copy(), inertia
    return best


def stain_clusters(df, image_dir, k, seed, out_dir):
    """Cluster IMAGES by colour statistics; returns a per-cell cluster id aligned with df."""
    files = list(pd.unique(df.image_filename))
    cache = out_dir / "stain_descriptors.csv"
    desc = None
    if cache.exists():
        d = pd.read_csv(cache, index_col=0)
        if set(files) <= set(d.index):
            desc = d.loc[files]
    if desc is None:
        print(f"computing stain descriptors for {len(files)} images ...")
        desc = pd.DataFrame([stain_descriptor(image_dir / f) for f in files], index=files)
        desc.to_csv(cache)
    X = desc.values.astype(np.float64)
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    k = max(2, min(k, len(files)))
    lab = kmeans(X, k, seed)
    mapping = dict(zip(files, lab))
    ids = df.image_filename.map(mapping).values.astype(int)

    tab = pd.crosstab(ids, df.label).reindex(columns=CLASSES, fill_value=0)
    tab.insert(0, "images", [len(set(df.image_filename[ids == c])) for c in tab.index])
    tab["cells"] = tab[CLASSES].sum(axis=1)
    tab[f"share_{CLASSES[0]}"] = (tab[CLASSES[0]] / tab["cells"]).round(2)
    tab["share_HSIL+SCC"] = ((tab["HSIL"] + tab["SCC"]) / tab["cells"]).round(2)
    tab.index.name = "stain_cluster"
    tab.to_csv(out_dir / "stain_cluster_composition.csv")
    pd.DataFrame({"image_filename": files, "stain_cluster": lab}).to_csv(out_dir / "stain_clusters.csv", index=False)
    print(f"\nimages grouped into {k} stain clusters (k-means on colour statistics):")
    print(tab.to_string())
    spread = tab["share_HSIL+SCC"].max() - tab["share_HSIL+SCC"].min()
    print(f"-> share of HSIL+SCC cells ranges from {tab['share_HSIL+SCC'].min():.2f} to "
          f"{tab['share_HSIL+SCC'].max():.2f} across clusters (spread {spread:.2f}); a large spread means "
          f"stain alone already predicts the class.\n")
    return ids


# --------------------------------------------------------------------------- evaluation
def macro_f1(y, p):
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    present = cm.sum(1) > 0
    return f1[present].mean(), rec, cm, present


def neighbours(emb, groups, kmax, device, chunk=1024):
    """Cosine neighbours. 'fair' excludes the query's whole image; 'leaky' excludes only itself."""
    E = torch.from_numpy(emb).float()
    E = F.normalize(E - E.mean(0, keepdim=True), dim=1).to(device)  # centre, then L2-normalise
    Et = E.T.contiguous()
    g = torch.from_numpy(np.ascontiguousarray(groups).copy()).to(device)
    N = E.shape[0]
    fair = np.full((N, kmax), -1, np.int64)
    leaky = np.empty(N, np.int64)
    ninf = float("-inf")
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        sim = E[s:e] @ Et
        ar = torch.arange(e - s, device=device)
        sim[ar, ar + s] = ninf
        leaky[s:e] = sim.argmax(1).cpu().numpy()
        sim.masked_fill_(g[s:e, None] == g[None, :], ninf)
        top = sim.topk(min(kmax, N), dim=1)
        idx = top.indices.cpu().numpy()
        idx[~np.isfinite(top.values.cpu().numpy())] = -1
        fair[s:e, :idx.shape[1]] = idx
    return fair, leaky


def knn_predict(fair, y, k, balanced, prior):
    N = len(y)
    votes = np.zeros((N, C))
    rows = np.arange(N)
    for r in range(k):
        nb = fair[:, r]
        ok = nb >= 0
        w = 1.0 + 1e-4 * (k - r)  # closer neighbours break ties
        votes[rows[ok], y[nb[ok]]] += w
    if balanced:
        votes = votes / prior[None, :]
    pred = votes.argmax(1)
    pred[(fair[:, 0] < 0)] = 0
    return pred


def bootstrap_ci(y, pred, groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    by_img = [np.where(groups == g)[0] for g in np.unique(groups)]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(by_img), len(by_img))
        idx = np.concatenate([by_img[i] for i in pick])
        vals.append(macro_f1(y[idx], pred[idx])[0])
    return np.percentile(vals, [2.5, 97.5])


def evaluate(emb, df, ks, device, n_boot, seed, conf_path=None, excl=None):
    """excl: per-cell group id whose members are all hidden from the query (default: its image)."""
    y = df.y_idx.values
    groups = df.group.values  # images: used for the same-image diagnostic and the bootstrap
    excl = groups if excl is None else excl
    N = len(y)
    prior = np.bincount(y, minlength=C) / N
    prior = np.maximum(prior, 1e-9)
    fair, leaky = neighbours(emb, excl, max(ks), device)

    row = {}
    row["nn1_acc_leaky(self-only excluded)"] = float((y[leaky] == y).mean())
    row["nn_same_image_frac"] = float((groups[leaky] == groups).mean())
    for k in ks:
        for bal in (False, True):
            pred = knn_predict(fair, y, k, bal, prior)
            f1, rec, cm, present = macro_f1(y, pred)
            tag = f"k{k}_{'bal' if bal else 'plain'}"
            row[f"{tag}_acc"] = float((pred == y).mean())
            row[f"{tag}_macroF1"] = float(f1)
            row[f"{tag}_balacc"] = float(rec[present].mean())
    kp = ks[-1]
    pred = knn_predict(fair, y, kp, True, prior)
    f1, rec, cm, present = macro_f1(y, pred)
    lo, hi = bootstrap_ci(y, pred, groups, n_boot, seed) if n_boot else (np.nan, np.nan)
    row["primary_macroF1"], row["primary_CI_lo"], row["primary_CI_hi"] = float(f1), lo, hi
    row["risk_acc(low vs high)"] = float((HIGH_RISK[pred] == HIGH_RISK[y]).mean())
    row["ordinal_MAE(classes)"] = float(np.abs(pred - y).mean())
    row["nn1_acc_fair"] = float((knn_predict(fair, y, 1, False, prior) == y).mean())
    for i, c in enumerate(CLASSES):
        row[f"recall_{c}"] = float(rec[i]) if present[i] else np.nan
    if conf_path is not None:
        pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES],
                     columns=[f"pred_{c}" for c in CLASSES]).to_csv(conf_path)
    return row


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classifications", required=True, type=Path)
    ap.add_argument("--image-dir", required=True, type=Path)
    ap.add_argument("--ckpt", type=Path, help="unet_resnet50_nuclei_final.pth (state_dict)")
    ap.add_argument("--out", type=Path, default=Path("embedding_results"))
    ap.add_argument("--encoders", default="imagenet,unet,random")
    ap.add_argument("--colors", default="raw,norm")
    ap.add_argument("--crops", default="128", help="comma list of native-pixel window sizes, e.g. 96,128,192")
    ap.add_argument("--input-size", type=int, default=0, help="resize crops to this before the network (0 = no resize)")
    ap.add_argument("--ks", default="1,5,15")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit-images", type=int, default=0, help="use a random subset of images (quick trial)")
    ap.add_argument("--bootstrap", type=int, default=200, help="image-level bootstrap resamples for the CI (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-cache", action="store_true", help="recompute embeddings even if cached in --out")
    ap.add_argument("--holdout", default="image",
                    help="comma list of: image (hide the query's image), stain (hide the query's whole stain "
                         "cluster of images). 'image,stain' runs both and prints the drop.")
    ap.add_argument("--stain-clusters", type=int, default=8, help="number of stain clusters for --holdout stain")
    a = ap.parse_args()

    device = (torch.device(a.device) if a.device != "auto" else
              torch.device("cuda") if torch.cuda.is_available() else
              torch.device("mps") if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else
              torch.device("cpu"))
    print("device:", device)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "emb").mkdir(exist_ok=True)
    (a.out / "confusion").mkdir(exist_ok=True)

    df = load_cells(a.classifications, a.image_dir, a.limit_images, a.seed)
    (a.out / "classes.json").write_text(json.dumps(CLASSES))   # lets other scripts refuse to compare across class sets
    key = df_hash(df)
    ks = sorted({int(k) for k in a.ks.split(",")})
    enc_names = [e.strip() for e in a.encoders.split(",") if e.strip()]
    colors = [c.strip() for c in a.colors.split(",") if c.strip()]
    crops = [int(c) for c in a.crops.split(",")]

    y = df.y_idx.values
    const_f1 = macro_f1(y, np.full_like(y, np.bincount(y).argmax()))[0]
    print(f"\nbaselines (always predict the majority class): accuracy {np.bincount(y).max() / len(y):.3f}, "
          f"macro-F1 {const_f1:.3f}; balanced-accuracy chance {1 / C:.3f}")
    sizes = np.bincount(df.group.values)
    print(f"chance rate of a nearest neighbour being from the same image: {(sizes ** 2).sum() / len(y) ** 2:.4f}\n")

    holdouts = {}
    for h in [h.strip() for h in a.holdout.split(",") if h.strip()]:
        if h == "image":
            holdouts[h] = df.group.values
        elif h == "stain":
            holdouts[h] = stain_clusters(df, a.image_dir, a.stain_clusters, a.seed, a.out)
        else:
            sys.exit(f"unknown --holdout '{h}' (use image and/or stain)")

    rows = []
    for crop in crops:
        isz = a.input_size or crop
        for color in colors:
            def cache(enc):
                return a.out / "emb" / f"{enc}_crop{crop}_in{isz}_{color}.npy"

            def fresh(enc):
                meta = cache(enc).with_suffix(".key")
                return (not a.no_cache and cache(enc).exists() and meta.exists()
                        and meta.read_text() == key)

            todo = [e for e in enc_names if not fresh(e)]
            if todo:
                print(f"[crop {crop}, {color}] embedding with: {', '.join(todo)}")
                encoders = {}
                for e in todo:
                    try:
                        encoders[e] = build_encoder(e, a.ckpt).to(device)
                    except Exception as ex:  # e.g. ImageNet weights cannot be downloaded
                        print(f"  !! skipping encoder '{e}': {type(ex).__name__}: {ex}")
                if encoders:
                    embs = embed_all(df, a.image_dir, crop, isz, color, encoders, a.batch, device)
                    for e, arr in embs.items():
                        np.save(cache(e), arr.astype(np.float16))
                        cache(e).with_suffix(".key").write_text(key)
                del encoders
            for e in enc_names:
                if not cache(e).exists():
                    continue
                emb = np.load(cache(e)).astype(np.float32)
                for hname, excl in holdouts.items():
                    cid = f"{e}_crop{crop}_{color}" + ("" if hname == "image" else f"_{hname}")
                    print(f"[eval:{hname}] {cid}")
                    r = evaluate(emb, df, ks, device, a.bootstrap, a.seed,
                                 a.out / "confusion" / f"{cid}.csv", excl=excl)
                    rows.append({"holdout": hname, "encoder": e, "color": color, "crop": crop, **r})

    if not rows:
        sys.exit("No embeddings were produced.")
    res = pd.DataFrame(rows).sort_values(["holdout", "primary_macroF1"], ascending=[True, False])
    res.to_csv(a.out / "results.csv", index=False)

    kp = ks[-1]
    pd.set_option("display.width", 220)
    for hname in holdouts:
        sub = res[res.holdout == hname]
        show = sub[["encoder", "color", "crop", "nn1_acc_fair", f"k{kp}_plain_acc", "primary_macroF1",
                    "primary_CI_lo", "primary_CI_hi", f"k{kp}_bal_balacc", "risk_acc(low vs high)",
                    "ordinal_MAE(classes)", "nn_same_image_frac"]].copy()
        show.columns = ["encoder", "color", "crop", "1NN_acc", f"kNN{kp}_acc", f"kNN{kp}bal_F1",
                        "F1_lo", "F1_hi", "balAcc", "risk_acc", "ordMAE", "sameImgNN"]
        what = {"image": "leave-one-image-out", "stain": f"leave-one-STAIN-CLUSTER-out ({a.stain_clusters} clusters)"}[hname]
        print(f"\n=== {what} kNN, ranked by macro-F1 of the class-balanced {kp}-NN vote ===")
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if len(holdouts) > 1 and {"image", "stain"} <= set(holdouts):
        keys = ["encoder", "color", "crop"]
        im = res[res.holdout == "image"].set_index(keys)
        st = res[res.holdout == "stain"].set_index(keys)
        cmp_ = pd.DataFrame({
            "F1_image": im.primary_macroF1, "F1_stain": st.primary_macroF1,
            "drop": im.primary_macroF1 - st.primary_macroF1,
            "recHSIL_img": im["recall_HSIL"], "recHSIL_stain": st["recall_HSIL"],
            "recSCC_img": im["recall_SCC"], "recSCC_stain": st["recall_SCC"],
            "risk_img": im["risk_acc(low vs high)"], "risk_stain": st["risk_acc(low vs high)"],
        }).reset_index().sort_values("F1_stain", ascending=False)
        print("\n=== how much of the score survives holding out whole stain clusters? ===")
        print(cmp_.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("A small drop means the score is mostly cell appearance. A large drop means stain / slide cues "
              "shared between images helped, OR that a class is concentrated in particular stains so its "
              "held-out cluster leaves little training data (check stain_cluster_composition.csv). The stain "
              "holdout is a deliberately harsh test: treat it as a lower bound, the image holdout as an upper bound.")
    print(f"\nfull table: {a.out / 'results.csv'} | confusion matrices: {a.out / 'confusion'}")
    print("Reading it: results whose F1 intervals overlap are not distinguishable on this data. "
          "A high 'sameImgNN' means neighbours are found within the same image (stain/field effects), "
          "not by cell appearance. (Intervals resample images; with stain holdout they ignore cluster-level "
          "variation, so treat them as optimistic.)")


if __name__ == "__main__":
    main()
