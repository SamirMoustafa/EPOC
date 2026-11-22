"""
Dataset registry and loaders.
==============================

Pass ``--dataset <name>`` to ``scripts/run_experiments.py``,
``scripts/eval_best_hps.py``, or ``scripts/sweep_hyperparams.py``.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.stats import invwishart
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from data import Dataset, GroupedClusteringInstance

_CACHE_DIR = Path(__file__).resolve().parent / ".cache"


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    loader: Literal["gmm", "gmm_isotropic", "mnist_pca", "openml_pca", "hf_mnist8m", "hf_imagenet1k", "feature_csv", "sklearn_tabular"]

    n_clusters: int
    n_samples: int | None = None
    dimension: int | None = None
    pca_dim: int | None = None
    openml_name: str | None = None
    hf_repo: str | None = None
    sklearn_source: str | None = None
    feature_dim: int | None = None
    feature_path: str | None = None
    gmm_variance: float | None = None
    # Equal-weight isotropic GMM layout (loader ``gmm_isotropic``).
    blob_sep: float | None = None
    blob_std: float | None = None
    n_per_cluster: int | None = None
    batch_seed: int | None = None

    val_frac: float = 0.02
    test_frac: float = 0.08
    split_seed: int = 1
    data_seed: int = 0
    batch_size: int = 1024

    lambda_min: float = 1.0
    lambda_max: float = 20.0
    large_batch: tuple[int, ...] = (512, 1024, 2048)
    max_iters: tuple[int, ...] = (50, 100, 200)
    n_inits: tuple[int, ...] = (5, 10, 20)
    max_centroids: tuple[int, ...] = (32, 64, 128, 256, 512)
    dace_max_iter: int = 100


DATASETS: dict[str, DatasetConfig] = {
    "gauss_2d_small": DatasetConfig(name="gauss_2d_small", loader="gmm_isotropic", n_samples=250, dimension=2, n_clusters=5, n_per_cluster=50, blob_sep=2.5, blob_std=0.4, data_seed=46, batch_seed=9, batch_size=42, val_frac=0.0, test_frac=0.0, lambda_min=0.01, lambda_max=50.0),
    "gauss_2d": DatasetConfig(name="gauss_2d", loader="gmm", n_samples=1_000_000, dimension=2, n_clusters=50, gmm_variance=100.0, lambda_min=0.01, lambda_max=50.0),
    "gauss_10d": DatasetConfig(name="gauss_10d", loader="gmm", n_samples=100_000, dimension=10, n_clusters=20, gmm_variance=0.5, lambda_min=0.01, lambda_max=50.0),
    "mnist": DatasetConfig(name="mnist", loader="mnist_pca", pca_dim=16, n_clusters=10, lambda_min=1.0, lambda_max=100.0),
    "fashion_mnist": DatasetConfig(name="fashion_mnist", loader="openml_pca", openml_name="Fashion-MNIST", pca_dim=16, n_clusters=10, lambda_min=5.0, lambda_max=120.0),
    "infmnist": DatasetConfig(name="infmnist", loader="hf_mnist8m", hf_repo="MarveenLee/MNIST8M", n_samples=400_000, n_clusters=10, lambda_min=1.0, lambda_max=200.0),
    "imagenet100": DatasetConfig(name="imagenet100", loader="hf_imagenet1k", hf_repo="clane9/imagenet-100", pca_dim=64, n_clusters=100, feature_dim=64, feature_path="data/external/imagenet100_swav_pca64.csv", lambda_min=1.0, lambda_max=200.0),
    "imagenet1k": DatasetConfig(name="imagenet1k", loader="hf_imagenet1k", hf_repo="ILSVRC/imagenet-1k", pca_dim=128, n_clusters=1000, feature_dim=128, feature_path="data/external/imagenet1k_swav_pca128.csv", lambda_min=5.0, lambda_max=200.0),
    "covertype": DatasetConfig(name="covertype", loader="sklearn_tabular", sklearn_source="covtype", n_clusters=7, lambda_min=10.0, lambda_max=200.0),
    "kddcup99": DatasetConfig(name="kddcup99", loader="sklearn_tabular", sklearn_source="kddcup99", n_clusters=5, lambda_min=5.0, lambda_max=200.0),
}


def list_datasets() -> list[str]:
    return list(DATASETS.keys())


def get_config(name: str) -> DatasetConfig:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset {name!r}; choices: {list_datasets()}")
    return DATASETS[name]


def load_dataset(name: str, *, seed: int | None = None, batch_size: int | None = None, train_fraction: float = 1.0, subsample_seed: int = 1) -> Dataset:
    cfg = get_config(name)
    data_seed = seed if seed is not None else cfg.data_seed
    bs = batch_size if batch_size is not None else cfg.batch_size
    loaders = {"gmm": _load_gmm, "gmm_isotropic": _load_gmm_isotropic, "mnist_pca": _load_mnist_pca, "openml_pca": _load_openml_pca, "hf_mnist8m": _load_hf_mnist8m, "sklearn_tabular": _load_sklearn_tabular, "feature_csv": _load_feature_csv, "hf_imagenet1k": _load_imagenet_hf}
    return loaders[cfg.loader](cfg, data_seed=data_seed, batch_size=bs, train_fraction=train_fraction, subsample_seed=subsample_seed)


def _cache_path(prefix: str, meta: dict) -> Path:
    h = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
    return _CACHE_DIR / f"{prefix}_{h}.npz"


def _split(features, labels, val_frac, test_frac, split_seed, *, stratify: bool = True):
    strat = labels if stratify else None
    train_x, test_x, train_y, test_y = train_test_split(features, labels, test_size=test_frac, random_state=split_seed, stratify=strat)
    train_x, val_x, train_y, val_y = train_test_split(train_x, train_y, test_size=val_frac, random_state=split_seed, stratify=train_y if stratify else None)
    return (train_x, train_y), (val_x, val_y), (test_x, test_y)


def _generate_gmm(n_samples: int, dim: int, n_clusters: int, seed: int, *, mixture_var: float):
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_samples, rng.dirichlet(np.ones(n_clusters)))
    x = np.zeros((n_samples, dim), dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.int64)
    centers = np.zeros((n_clusters, dim), dtype=np.float64)
    idx = 0
    for k in range(n_clusters):
        n_k = int(counts[k])
        centers[k] = rng.multivariate_normal(np.zeros(dim), mixture_var * np.eye(dim))
        cov = invwishart(df=dim + 2, scale=np.eye(dim)).rvs(random_state=rng)
        if n_k:
            x[idx : idx + n_k] = rng.multivariate_normal(centers[k], cov, size=n_k)
            y[idx : idx + n_k] = k
            idx += n_k
    x -= x.mean()
    std = x.std()
    if std > 0:
        x /= std
    return x, y, centers


def _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, component_centers, batch_size, data_seed, cluster_std, *, batch_seed: int | None = None) -> Dataset:
    rng = np.random.default_rng(batch_seed if batch_seed is not None else data_seed)
    features = {i: train_x[i].astype(float, copy=False) for i in range(len(train_x))}
    ground_truth = {i: int(train_y[i]) for i in range(len(train_y))}
    keys = list(features.keys())
    rng.shuffle(keys)
    batches = [keys[i : i + batch_size] for i in range(0, len(keys), batch_size)]
    instance = GroupedClusteringInstance(features=features, ground_truth=ground_truth, batch_size=batch_size, batches=batches, component_centers=component_centers.astype(float, copy=False), cluster_std=cluster_std)
    return Dataset(train_x=train_x.astype(float, copy=False), train_y=train_y.astype(np.int64, copy=False), val_x=val_x.astype(float, copy=False), val_y=val_y.astype(np.int64, copy=False), test_x=test_x.astype(float, copy=False), test_y=test_y.astype(np.int64, copy=False), instance=instance)


def _subsample_train(train_x, train_y, train_fraction, subsample_seed):
    if train_fraction >= 1.0:
        return train_x, train_y
    n_keep = max(1, int(len(train_x) * train_fraction))
    keep = np.random.default_rng(subsample_seed).choice(len(train_x), size=n_keep, replace=False)
    return train_x[keep], train_y[keep]


def _generate_isotropic_gmm(*, n_per_cluster: int, n_clusters: int, sep: float, std: float, seed: int, dim: int = 2):
    """Equal-sized isotropic Gaussian mixture with centers on a regular polygon."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, n_clusters, endpoint=False)
    centers = np.zeros((n_clusters, dim), dtype=np.float64)
    centers[:, 0] = sep * np.cos(angles)
    centers[:, 1] = sep * np.sin(angles)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for k in range(n_clusters):
        xs.append(rng.normal(centers[k], std, size=(n_per_cluster, dim)))
        ys.append(np.full(n_per_cluster, k, dtype=np.int64))
    x = np.vstack(xs)
    y = np.concatenate(ys)
    mean = x.mean()
    x -= mean
    scale = float(x.std())
    cluster_std = float(std)
    if scale > 0:
        x /= scale
        centers = (centers - mean) / scale
        cluster_std = std / scale
    return x.astype(np.float64, copy=False), y, centers, cluster_std


def _load_gmm_isotropic(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    if cfg.n_per_cluster is None or cfg.blob_sep is None or cfg.blob_std is None:
        raise ValueError(f"dataset {cfg.name!r} requires n_per_cluster, blob_sep, blob_std")
    if cfg.dimension is None:
        raise ValueError(f"dataset {cfg.name!r} requires dimension")
    raw_x, raw_y, component_centers, cluster_std = _generate_isotropic_gmm(n_per_cluster=cfg.n_per_cluster, n_clusters=cfg.n_clusters, sep=cfg.blob_sep, std=cfg.blob_std, seed=data_seed, dim=cfg.dimension)
    if cfg.val_frac <= 0.0 and cfg.test_frac <= 0.0:
        train_x, train_y = raw_x, raw_y
        val_x = np.empty((0, cfg.dimension), dtype=np.float64)
        val_y = np.empty((0), dtype=np.int64)
        test_x = np.empty((0, cfg.dimension), dtype=np.float64)
        test_y = np.empty((0), dtype=np.int64)
    else:
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(raw_x, raw_y, cfg.val_frac, cfg.test_frac, cfg.split_seed)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, component_centers, batch_size, data_seed, cluster_std, batch_seed=cfg.batch_seed)


def _load_gmm(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    if cfg.gmm_variance is None:
        raise ValueError(f"dataset {cfg.name!r} requires gmm_variance")
    mixture_var = cfg.gmm_variance
    meta = {"dimension": cfg.dimension, "gmm_variance": mixture_var, "n_clusters": cfg.n_clusters, "n_samples": cfg.n_samples, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path("gmm", meta)
    if cache.is_file():
        with np.load(cache) as z:
            train_x, train_y, val_x, val_y, test_x, test_y, component_centers = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"], z["component_centers"]
    else:
        raw_x, raw_y, component_centers = _generate_gmm(cfg.n_samples, cfg.dimension, cfg.n_clusters, data_seed, mixture_var=mixture_var)
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(raw_x, raw_y, cfg.val_frac, cfg.test_frac, cfg.split_seed)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y, component_centers=component_centers)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, component_centers, batch_size, data_seed, np.sqrt(mixture_var))


def _torchvision_mnist_train(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the torchvision MNIST training images and labels.

    torchvision loads torch, which ships its own OpenMP runtime.  On macOS a
    second OpenMP runtime next to the one of the C++ extension crashes the
    process, so torch runs in a separate interpreter and hands the arrays back
    through an .npz file.
    """
    root.mkdir(parents=True, exist_ok=True)
    out = root / "mnist_train_arrays.npz"
    code = "import sys, numpy as np\nfrom torchvision.datasets import MNIST\nds = MNIST(root=sys.argv[1], train=True, download=True)\nnp.savez(sys.argv[2], images=ds.data.numpy(), labels=ds.targets.numpy())\n"
    subprocess.run([sys.executable, "-c", code, str(root), str(out)], check=True)
    with np.load(out) as z:
        images, labels = z["images"], z["labels"]
    out.unlink()
    return images, labels


def _load_mnist_pca(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    meta = {"pca_dim": cfg.pca_dim, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path("mnist_pca", meta)
    if cache.is_file():
        with np.load(cache) as z:
            train_x, train_y, val_x, val_y, test_x, test_y = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    else:
        images, labels = _torchvision_mnist_train(_CACHE_DIR / "torchvision")
        x = images.reshape(len(images), -1).astype(np.float64)
        y = labels.astype(np.int64)
        x = PCA(n_components=cfg.pca_dim, random_state=data_seed).fit_transform(x)
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(x, y, cfg.val_frac, cfg.test_frac, cfg.split_seed, stratify=True)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, np.empty((0, cfg.pca_dim)), batch_size, data_seed, 0.0)


def _load_openml_pca(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    meta = {"openml_name": cfg.openml_name, "pca_dim": cfg.pca_dim, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path("openml_pca", meta)
    if cache.is_file():
        with np.load(cache) as z:
            train_x, train_y, val_x, val_y, test_x, test_y = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    else:
        from sklearn.datasets import fetch_openml

        data = fetch_openml(cfg.openml_name, version=1, as_frame=False)
        x = data.data.astype(np.float64)
        if data.target.dtype.kind in ("i", "u"):
            y = data.target.astype(np.int64)
        else:
            labels = sorted(set(data.target))
            y = np.array([labels.index(v) for v in data.target], dtype=np.int64)
        x = PCA(n_components=cfg.pca_dim, random_state=data_seed).fit_transform(x)
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(x, y, cfg.val_frac, cfg.test_frac, cfg.split_seed, stratify=True)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, np.empty((0, cfg.pca_dim)), batch_size, data_seed, 0.0)


def _load_hf_mnist8m(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    meta = {"hf_repo": cfg.hf_repo, "n_samples": cfg.n_samples, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path("mnist8m", meta)
    if cache.is_file():
        with np.load(cache) as z:
            train_x, train_y, val_x, val_y, test_x, test_y = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    else:
        import h5py
        from huggingface_hub import hf_hub_download
        from scipy.io import loadmat

        h5_path = hf_hub_download(cfg.hf_repo, "MNIST8M_data.h5", repo_type="dataset")
        labels_path = hf_hub_download(cfg.hf_repo, "labels.mat", repo_type="dataset")
        y = loadmat(labels_path)["labels"].ravel()[: cfg.n_samples].astype(np.int64)
        with h5py.File(h5_path, "r") as f:
            x = f["MNIST8M"][:, : cfg.n_samples].T.astype(np.float64) / 255.0
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(x, y, cfg.val_frac, cfg.test_frac, cfg.split_seed, stratify=True)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    dim = train_x.shape[1]
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, np.empty((0, dim)), batch_size, data_seed, 0.0)


def _load_sklearn_tabular(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    meta = {"sklearn_source": cfg.sklearn_source, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path("tabular", meta)
    if cache.is_file():
        with np.load(cache) as z:
            train_x, train_y, val_x, val_y, test_x, test_y = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    else:
        if cfg.sklearn_source == "covtype":
            x, y = _load_covtype()
        elif cfg.sklearn_source == "kddcup99":
            x, y = _load_kddcup99()
        else:
            raise ValueError(f"unknown sklearn_source: {cfg.sklearn_source!r}")
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(x, y, cfg.val_frac, cfg.test_frac, cfg.split_seed, stratify=True)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    dim = train_x.shape[1]
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, np.empty((0, dim)), batch_size, data_seed, 0.0)


def _load_covtype():
    from sklearn.datasets import fetch_covtype

    data = fetch_covtype()
    x = data.data.astype(np.float64)
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1).clip(min=1e-12)
    y = data.target.astype(np.int64) - 1
    print(f"  covertype: {x.shape[0]} samples, {x.shape[1]} features, {len(np.unique(y))} classes", flush=True)
    return x, y


def _load_kddcup99():
    from sklearn.datasets import fetch_kddcup99
    from sklearn.preprocessing import OneHotEncoder

    data = fetch_kddcup99(percent10=True)
    cat_cols = [1, 2, 3]
    num_cols = [i for i in range(data.data.shape[1]) if i not in cat_cols]
    x_num = np.array(data.data[:, num_cols].tolist(), dtype=np.float64)
    x_cat = np.array(data.data[:, cat_cols].tolist(), dtype=str)
    x = np.hstack([x_num, OneHotEncoder(sparse_output=False, dtype=np.float64).fit_transform(x_cat)])
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1).clip(min=1e-12)
    y = _collapse_kdd_labels(data.target)
    print(f"  kddcup99: {x.shape[0]} samples, {x.shape[1]} features, {len(np.unique(y))} classes", flush=True)
    return x, y


def _collapse_kdd_labels(raw_labels):
    label_str = np.array([label.decode() if isinstance(label, bytes) else str(label) for label in raw_labels])
    dos = {"back", "land", "neptune", "pod", "smurf", "teardrop"}
    r2l = {"ftp_write", "guess_passwd", "imap", "multihop", "phf", "spy", "warezclient", "warezmaster"}
    u2r = {"buffer_overflow", "loadmodule", "perl", "rootkit"}
    probe = {"ipsweep", "nmap", "portsweep", "satan"}
    out = np.zeros(len(label_str), dtype=np.int64)
    for i, s in enumerate(label_str):
        s = s.rstrip(".")
        if s == "normal":
            out[i] = 0
        elif s in dos:
            out[i] = 1
        elif s in r2l:
            out[i] = 2
        elif s in u2r:
            out[i] = 3
        elif s in probe:
            out[i] = 4
    return out


def _load_feature_csv(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    path = Path(cfg.feature_path)
    if not path.is_file():
        raise FileNotFoundError(f"feature CSV not found: {path.resolve()}")
    dim = cfg.feature_dim
    meta = {"feature_path": str(path.resolve()), "feature_dim": dim, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path("feature_csv", meta)
    if cache.is_file():
        with np.load(cache) as z:
            train_x, train_y, val_x, val_y, test_x, test_y = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    else:
        data = np.loadtxt(path, delimiter=",", dtype=np.float64)
        x, y = data[:, :dim], data[:, dim].astype(np.int64)
        perm = np.random.default_rng(cfg.split_seed).permutation(len(y))
        x, y = x[perm], y[perm]
        (train_x, train_y), (val_x, val_y), (test_x, test_y) = _split(x, y, cfg.val_frac, cfg.test_frac, cfg.split_seed)
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y, test_x=test_x, test_y=test_y)
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, np.empty((0, dim)), batch_size, data_seed, 0.0)


def _load_imagenet_hf(cfg, *, data_seed, batch_size, train_fraction, subsample_seed):
    csv_path = Path(cfg.feature_path) if cfg.feature_path else None
    if csv_path and csv_path.is_file():
        return _load_feature_csv(cfg, data_seed=data_seed, batch_size=batch_size, train_fraction=train_fraction, subsample_seed=subsample_seed)
    meta = {"hf_repo": cfg.hf_repo, "pca_dim": cfg.pca_dim, "val_frac": cfg.val_frac, "test_frac": cfg.test_frac, "split_seed": cfg.split_seed, "data_seed": data_seed}
    cache = _cache_path(cfg.name, meta)
    if not cache.is_file():
        raise FileNotFoundError(f"{cfg.name} cache missing at {cache}. Run scripts/prepare_imagenet_features.py --dataset {cfg.name} or add CSV at {cfg.feature_path}")
    with np.load(cache) as z:
        train_x, train_y, val_x, val_y, test_x, test_y = z["train_x"], z["train_y"], z["val_x"], z["val_y"], z["test_x"], z["test_y"]
    train_x, train_y = _subsample_train(train_x, train_y, train_fraction, subsample_seed)
    dim = train_x.shape[1]
    return _build_dataset(train_x, train_y, val_x, val_y, test_x, test_y, np.empty((0, dim)), batch_size, data_seed, 0.0)
