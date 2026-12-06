"""Best hyperparameters from the README table (highest test NMI).

Used by ``eval_best_hps.py`` and ``compare_speculate_baseline.py``.
Optuna discovery stays in ``sweep_hyperparams.py`` (untouched).
"""

from __future__ import annotations

from typing import Any

PAPER_DATASETS = ("gauss_2d", "gauss_10d", "mnist", "fashion_mnist", "infmnist", "imagenet100", "imagenet1k", "covertype", "kddcup99")

# dataset -> method -> knobs used by run_experiments._run_method_impl
BEST_HPS: dict[str, dict[str, dict[str, Any]]] = {
    "gauss_2d": {
        "kmeans": {"max_iter": 50, "n_init": 5},
        "minibatch_kmeans": {"batch_size": 1024, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 0.272285, "max_iter": 50, "permute_order": False},
        "dc_dp_means": {"lambda_": 0.173173, "max_iter": 50},
        "p_dp_means": {"lambda_": 0.159529, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 0.187985, "max_iter": 50, "n_init": 5},
        "dace": {"lambda_": 0.294921, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 0.256671, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 0.156842, "batch_size": 1024, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 0.171428, "batch_size": 512, "maximum_centroids": 64},
        "gemm_epoc": {"lambda_": 0.171428, "batch_size": 512, "maximum_centroids": 64},
    },
    "gauss_10d": {
        "kmeans": {"max_iter": 100, "n_init": 5},
        "minibatch_kmeans": {"batch_size": 512, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 28.6873, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 0.001, "max_iter": 100},
        "p_dp_means": {"lambda_": 3.4458, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 0.001, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 25.4379, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 15.7462, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 0.001, "batch_size": 512, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 12.0027, "batch_size": 512, "maximum_centroids": 64},
        "gemm_epoc": {"lambda_": 12.0027, "batch_size": 512, "maximum_centroids": 64},
    },
    "mnist": {
        "kmeans": {"max_iter": 50, "n_init": 10},
        "minibatch_kmeans": {"batch_size": 1024, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 26.297, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 0.1, "max_iter": 100},
        "p_dp_means": {"lambda_": 4.28133, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 0.1, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 26.4827, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 17.1802, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 20.7833, "batch_size": 1024, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 0.1, "batch_size": 512, "maximum_centroids": 128},
        "gemm_epoc": {"lambda_": 0.1, "batch_size": 512, "maximum_centroids": 128},
    },
    "fashion_mnist": {
        "kmeans": {"max_iter": 100, "n_init": 10},
        "minibatch_kmeans": {"batch_size": 8192, "max_iter": 100, "n_init": 5},
        "dp_means": {"lambda_": 54.2971, "max_iter": 50, "permute_order": False},
        "dc_dp_means": {"lambda_": 70.8944, "max_iter": 50, "n_init": 10},
        "p_dp_means": {"lambda_": 6.04045, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 80.8819, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 82.175, "max_iter": 100, "n_init": 10, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 80.7834, "max_iter": 100, "n_init": 10, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 49.138, "batch_size": 16, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 44.4659, "batch_size": 512, "maximum_centroids": 32},
        "gemm_epoc": {"lambda_": 44.4659, "batch_size": 512, "maximum_centroids": 32},
    },
    "infmnist": {
        "kmeans": {"max_iter": 100, "n_init": 5},
        "minibatch_kmeans": {"batch_size": 1024, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 81.1131, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 0.1, "max_iter": 50},
        "p_dp_means": {"lambda_": 7.29168, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 0.1, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 65.7933, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 0.123936, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 0.1, "batch_size": 512, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 0.1, "batch_size": 512, "maximum_centroids": 512},
        "gemm_epoc": {"lambda_": 0.1, "batch_size": 512, "maximum_centroids": 512},
    },
    "imagenet100": {
        "kmeans": {"max_iter": 50, "n_init": 5},
        "minibatch_kmeans": {"batch_size": 2048, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 6.45378, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 0.1, "max_iter": 50},
        "p_dp_means": {"lambda_": 2.22967, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 0.1, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 4.88323, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 0.1, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 0.1, "batch_size": 512, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 0.1, "batch_size": 512, "maximum_centroids": 256},
        "gemm_epoc": {"lambda_": 0.1, "batch_size": 512, "maximum_centroids": 256},
    },
    "imagenet1k": {
        "kmeans": {"max_iter": 50, "n_init": 10},
        "minibatch_kmeans": {"batch_size": 1024, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 37.3414, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 30, "max_iter": 50},
        "p_dp_means": {"lambda_": 30, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 80.3399, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 30, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 30, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 30, "batch_size": 512, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 30, "batch_size": 512, "maximum_centroids": 512},
        "gemm_epoc": {"lambda_": 30, "batch_size": 512, "maximum_centroids": 512},
    },
    "covertype": {
        "kmeans": {"max_iter": 50, "n_init": 5},
        "minibatch_kmeans": {"batch_size": 512, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 120, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 85.1012, "max_iter": 50},
        "p_dp_means": {"lambda_": 62.2783, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 85.1012, "max_iter": 50, "n_init": 5},
        "dace": {"lambda_": 90.9188, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 98.2725, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 203.175, "batch_size": 512, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 88.9318, "batch_size": 512, "maximum_centroids": 32},
        "gemm_epoc": {"lambda_": 88.9318, "batch_size": 512, "maximum_centroids": 32},
    },
    "kddcup99": {
        "kmeans": {"max_iter": 50, "n_init": 5},
        "minibatch_kmeans": {"batch_size": 2048, "max_iter": 50, "n_init": 5},
        "dp_means": {"lambda_": 318.777, "max_iter": 50, "permute_order": True},
        "dc_dp_means": {"lambda_": 0.5, "max_iter": 50},
        "p_dp_means": {"lambda_": 70.8994, "max_iter": 3, "processes": 1},
        "pdc_dp_means": {"lambda_": 0.5, "max_iter": 100, "n_init": 5},
        "dace": {"lambda_": 316.449, "max_iter": 100, "processes": 4},
        "dace_pdc_dp_means": {"lambda_": 8583.81, "max_iter": 100, "processes": 4},
        "minibatch_pdc_dp_means": {"lambda_": 92.8859, "batch_size": 512, "max_iter": 50, "n_init": 1},
        "online": {"lambda_": 0.5, "batch_size": 2048, "maximum_centroids": 256},
        "gemm_epoc": {"lambda_": 0.5, "batch_size": 2048, "maximum_centroids": 256},
    },
}


def online_hps(dataset: str) -> tuple[float, int, int]:
    """Return (lambda_, batch_size, maximum_centroids) for Online / ablation."""
    hp = BEST_HPS[dataset]["online"]
    return float(hp["lambda_"]), int(hp["batch_size"]), int(hp["maximum_centroids"])
