#!/usr/bin/env python3
"""One-time ImageNet feature cache builder.

Downloads HF images, runs SwAV ResNet50 feature extraction, PCA, and saves
train/val/test splits to ``.cache/``.

Usage::

    python scripts/prepare_imagenet_features.py --dataset imagenet100
    python scripts/prepare_imagenet_features.py --dataset imagenet1k --device cuda

Requirements (install if missing)::

    pip install datasets torch torchvision

After this script completes, ``load_dataset("imagenet100")`` (or ``imagenet1k``)
will hit the cached ``.npz`` and never touch images again.

For exact paper reproduction without image download, place a Dinari-format CSV
at ``data/external/<name>_swav_pca<dim>.csv`` — the loader auto-detects it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from datasets import _CACHE_DIR, _cache_path, _split, get_config

# Save refs to our module's deps (still importable via sys.path), then un-shadow
# so that `from datasets import load_dataset` later gets the HF library.
_our_ds = sys.modules.pop("datasets")
_repo_path = sys.path.pop(0)  # remove REPO from search path

BATCH_SIZE = 256
SWAV_URL = "https://dl.fbaipublicfiles.com/deepcluster/swav_800ep_pretrain.pth.tar"

IMAGENET_DATASETS = {"imagenet100", "imagenet1k"}


def _check_deps():
    missing = []
    for lib in ["torch", "torchvision", "datasets"]:
        try:
            __import__(lib)
        except ImportError:
            missing.append(lib)
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Install with:  pip install datasets torch torchvision")
        raise SystemExit(1)


def _load_swav_resnet50(device: str):
    """Load SwAV-pretrained ResNet50 (2048-D output, no final classification head)."""
    import torch
    import torchvision.models as models

    print(f"Downloading SwAV checkpoint from {SWAV_URL} ...", flush=True)
    state_dict = torch.hub.load_state_dict_from_url(SWAV_URL, progress=True)

    backbone = {}
    for k, v in state_dict.items():
        k = k.replace("module.", "")
        if k.startswith("projection_head"):
            continue
        backbone[k] = v

    model = models.resnet50(num_classes=1000)
    model.fc = torch.nn.Identity()
    backbone.pop("linear.weight", None)
    backbone.pop("linear.bias", None)

    missing, unexpected = model.load_state_dict(backbone, strict=False)
    if missing:
        print(f"  Note: {len(missing)} missing keys (expected for num_classes=0)", flush=True)
    if unexpected:
        print(f"  Note: {len(unexpected)} unexpected keys (projection head, etc.)", flush=True)

    model.to(device)
    model.eval()
    return model


def _extract_features(model, dataloader, device: str) -> tuple[np.ndarray, np.ndarray]:
    import torch

    features_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    total = len(dataloader.dataset)

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            images = batch["image"].to(device)
            labels = batch["label"].cpu().numpy()
            feats = model(images).cpu().numpy()
            features_list.append(feats)
            labels_list.append(labels)
            if (i + 1) % 50 == 0:
                done = min((i + 1) * BATCH_SIZE, total)
                print(f"  features: {done}/{total} images", flush=True)

    return np.concatenate(features_list), np.concatenate(labels_list)


def main():
    _check_deps()

    import torch
    from sklearn.decomposition import PCA
    from torch.utils.data import DataLoader
    from torchvision import transforms

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=sorted(IMAGENET_DATASETS), help="which ImageNet benchmark to prepare")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="torch device (default: cuda if available, else cpu)")
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE, help=f"inference batch size (default: {BATCH_SIZE})")
    args = p.parse_args()

    cfg = get_config(args.dataset)

    # ---- cache path (same as _load_imagenet_hf uses) ----------------------
    meta = {
        "hf_repo": cfg.hf_repo,
        "pca_dim": cfg.pca_dim,
        "val_frac": cfg.val_frac,
        "test_frac": cfg.test_frac,
        "split_seed": cfg.split_seed,
        "data_seed": cfg.data_seed,
    }
    cache = _cache_path(cfg.name, meta)
    if cache.is_file():
        print(f"Cache already exists: {cache}")
        print("Delete it to rebuild.  Aborting.")
        return

    # ---- download images --------------------------------------------------
    from datasets import load_dataset as hf_load  # HF library (no conflict now)

    print(f"Loading {cfg.hf_repo} (train split) ...", flush=True)
    hf_ds = hf_load(cfg.hf_repo, split="train")
    print(f"  {len(hf_ds)} images, {cfg.n_clusters} classes", flush=True)

    # ---- torch transforms -------------------------------------------------
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def preprocess(batch):
        batch["image"] = [transform(img.convert("RGB")) for img in batch["image"]]
        return batch

    hf_ds.set_transform(preprocess)
    loader = DataLoader(hf_ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # ---- extract SwAV features --------------------------------------------
    device = torch.device(args.device)
    model = _load_swav_resnet50(device)
    print("Extracting features ...", flush=True)
    X_2048, y = _extract_features(model, loader, device)
    print(f"Features: {X_2048.shape}, labels: {y.shape}", flush=True)

    # ---- PCA --------------------------------------------------------------
    print(f"PCA {X_2048.shape[1]} -> {cfg.pca_dim} ...", flush=True)
    pca = PCA(n_components=cfg.pca_dim, random_state=cfg.data_seed)
    X = pca.fit_transform(X_2048)
    explained = pca.explained_variance_ratio_.sum()
    print(f"  explained variance: {explained:.3f}", flush=True)

    # ---- split + cache ----------------------------------------------------
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(
        X,
        y,
        cfg.val_frac,
        cfg.test_frac,
        cfg.split_seed,
    )
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        train_x=train_x,
        train_y=train_y,
        val_x=val_x,
        val_y=val_y,
        test_x=test_x,
        test_y=test_y,
    )
    print(f"Cached to {cache}", flush=True)
    print(f"  train={train_x.shape}, val={val_x.shape}, test={test_x.shape}", flush=True)
    print(f"Done.  `load_dataset('{cfg.name}')` will now use this cache.")


if __name__ == "__main__":
    main()
