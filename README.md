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

