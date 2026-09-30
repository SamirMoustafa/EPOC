# EPOC: Exact Parallel Online Clustering

Parallel online mini-batch DP-Means that preserves the sequential *Online* clustering trajectory.

EPOC assigns a batch in parallel against frozen centroids, verifies against reconstructed prefix states, and repairs mismatches so the exact variant matches sequential Online bit-for-bit; GEMM-EPOC matches up to floating-point rounding.

## Clustering trajectories (batch by batch)

<table>
  <tr>
    <th width="25%">Online<br/><small>[MacQueen, 1967; Kulis &amp; Jordan, 2012; Dinari &amp; Freifeld, 2022]</small></th>
    <th width="25%">MiniBatch PDC-DP<br/><small>[Dinari &amp; Freifeld, 2022]</small></th>
    <th width="25%">EPOC (ours)</th>
    <th width="25%">GEMM-EPOC (ours)</th>
  </tr>
  <tr>
    <td width="25%"><img src="plot/Online_solution.gif" width="100%" alt="Online" /></td>
    <td width="25%"><img src="plot/MiniBatch_PDC-DP_solution.gif" width="100%" alt="MiniBatch PDC-DP" /></td>
    <td width="25%"><img src="plot/EPOC_solution.gif" width="100%" alt="EPOC" /></td>
    <td width="25%"><img src="plot/GEMM-EPOC_solution.gif" width="100%" alt="GEMM-EPOC" /></td>
  </tr>
</table>

## Final assigning

<table>
  <tr>
    <th width="25%">Online<br/><small>[MacQueen, 1967; Kulis &amp; Jordan, 2012; Dinari &amp; Freifeld, 2022]</small></th>
    <th width="25%">MiniBatch PDC-DP<br/><small>[Dinari &amp; Freifeld, 2022]</small></th>
    <th width="25%">EPOC (ours)</th>
    <th width="25%">GEMM-EPOC (ours)</th>
  </tr>
  <tr>
    <td width="25%"><img src="plot/Online_solution.png" width="100%" alt="Online" /></td>
    <td width="25%"><img src="plot/MiniBatch_PDC-DP_solution.png" width="100%" alt="MiniBatch PDC-DP" /></td>
    <td width="25%"><img src="plot/EPOC_solution.png" width="100%" alt="EPOC" /></td>
    <td width="25%"><img src="plot/GEMM-EPOC_solution.png" width="100%" alt="GEMM-EPOC" /></td>
  </tr>
</table>


## GemmEPOC (PyTorch + optional CUDA)

Optional torch front-end for GEMM-EPOC — same algorithm as
`MiniBatchPDCDPMeans(variant="gemm_epoc")`, taking torch tensors:

```python
from parallel_online_minibatch_dp_means.gemm_epoc_torch import GemmEPOC, cuda_extension_available
model = GemmEPOC(lambda_=1.0, maximum_centroids=32)
model.partial_fit(features)   # torch.Tensor, any dtype/device
labels = model.predict(features)
```

- Pure-PyTorch ATen path runs everywhere; float64 matches the C++ `gemm_epoc`
  engine to rtol=atol=1e-10 (predict labels exact, repairs identical).
- If `nvcc` is available at install time, an optional CUDA extension
  (`parallel_online_minibatch_dp_means.gemm_epoc_cuda`) is built automatically
  (Ampere+ fatbin + forward PTX; no Blackwell-only targets) and used for CUDA
  float32/float64 batches. Without a CUDA toolkit the package still installs
  and uses the PyTorch path. Force a CPU-only build with `EPOC_FORCE_CPU=1`;
  force the aggregate kernel path with `EPOC_GEMM_AGGREGATE={auto|privatize|sort}`.
- Install torch explicitly: `uv sync --extra torch`. `cuda_extension_available()`
  reports whether the extension loaded.
