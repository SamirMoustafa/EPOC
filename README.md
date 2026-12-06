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

## Best hyperparameters (highest test NMI)

One recipe table for every **dataset × method**: the hyperparameter setting with the **highest test NMI** among completed sweeps.

`—` = unused knob. Online / GEMM-EPOC / NoRepair ablation uses the `online` λ / batch / max_centroids (hardcoded in `scripts/best_hyperparams.py`). To reproduce Q1 tables without Optuna: `uv run python scripts/eval_best_hps.py --dataset mnist`. Optuna rediscovery remains in `scripts/sweep_hyperparams.py`.

<table>
<thead>
<tr>
<th>Dataset</th>
<th>Method</th>
<th>Test NMI</th>
<th>K</th>
<th>λ</th>
<th>batch</th>
<th>max_iter</th>
<th>n_init</th>
<th>processes</th>
<th>max_centroids</th>
<th>permute</th>
</tr>
</thead>
<tbody>
<tr>
<th rowspan="11"><code>gauss_2d</code></th>
<td><code>kmeans</code></td>
<td align="right">0.8732±0.0039</td>
<td align="right">50.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.8709±0.0042</td>
<td align="right">50.0±0.0</td>
<td align="right">—</td>
<td align="right">1024</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.8969±0.0000</td>
<td align="right">34.0±0.0</td>
<td align="right">0.272285</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">False</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.8948±0.0000</td>
<td align="right">46.0±0.0</td>
<td align="right">0.173173</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.8858±0.0000</td>
<td align="right">50.0±0.0</td>
<td align="right">0.159529</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.8943±0.0001</td>
<td align="right">43.0±0.0</td>
<td align="right">0.187985</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.8824±0.0000</td>
<td align="right">40.0±0.0</td>
<td align="right">0.294921</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.8786±0.0056</td>
<td align="right">41.6±1.3</td>
<td align="right">0.256671</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.8979±0.0000</td>
<td align="right">47.0±0.0</td>
<td align="right">0.156842</td>
<td align="right">1024</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.8983±0.0000</td>
<td align="right">45.0±0.0</td>
<td align="right">0.171428</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">64</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.8983±0.0000</td>
<td align="right">45.0±0.0</td>
<td align="right">0.171428</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">64</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>gauss_10d</code></th>
<td><code>kmeans</code></td>
<td align="right">0.6214±0.0056</td>
<td align="right">20.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.6023±0.0208</td>
<td align="right">20.0±0.0</td>
<td align="right">—</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.6672±0.0042</td>
<td align="right">78.5±2.0</td>
<td align="right">28.6873</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.6626±0.0000</td>
<td align="right">101.0±0.0</td>
<td align="right">0.001</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.6089±0.0000</td>
<td align="right">337.0±0.0</td>
<td align="right">3.4458</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.6619±0.0015</td>
<td align="right">101.0±0.0</td>
<td align="right">0.001</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.6416±0.0000</td>
<td align="right">79.0±0.0</td>
<td align="right">25.4379</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.6326±0.0016</td>
<td align="right">141.1±1.4</td>
<td align="right">15.7462</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.6221±0.0000</td>
<td align="right">178.0±0.0</td>
<td align="right">0.001</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.6344±0.0025</td>
<td align="right">64.0±0.0</td>
<td align="right">12.0027</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">64</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.6344±0.0025</td>
<td align="right">64.0±0.0</td>
<td align="right">12.0027</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">64</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>mnist</code></th>
<td><code>kmeans</code></td>
<td align="right">0.5081±0.0024</td>
<td align="right">10.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">10</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.4431±0.0321</td>
<td align="right">10.0±0.0</td>
<td align="right">—</td>
<td align="right">1024</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.5393±0.0020</td>
<td align="right">81.2±2.2</td>
<td align="right">26.297</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.5382±0.0000</td>
<td align="right">101.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.4930±0.0000</td>
<td align="right">615.0±0.0</td>
<td align="right">4.28133</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.5336±0.0019</td>
<td align="right">101.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.5131±0.0000</td>
<td align="right">102.0±0.0</td>
<td align="right">26.4827</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.5033±0.0017</td>
<td align="right">271.5±4.9</td>
<td align="right">17.1802</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.5127±0.0000</td>
<td align="right">52.0±0.0</td>
<td align="right">20.7833</td>
<td align="right">1024</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.5160±0.0057</td>
<td align="right">107.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">128</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.5160±0.0057</td>
<td align="right">107.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">128</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>fashion_mnist</code></th>
<td><code>kmeans</code></td>
<td align="right">0.5219±0.0057</td>
<td align="right">10.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">10</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.4951±0.0221</td>
<td align="right">10.0±0.0</td>
<td align="right">—</td>
<td align="right">8192</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.5155±0.0000</td>
<td align="right">25.0±0.0</td>
<td align="right">54.2971</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">False</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.5303±0.0000</td>
<td align="right">12.0±0.0</td>
<td align="right">70.8944</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">10</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.4748±0.0000</td>
<td align="right">150.0±0.0</td>
<td align="right">6.04045</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.5456±0.0051</td>
<td align="right">13.1±0.3</td>
<td align="right">80.8819</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.5413±0.0000</td>
<td align="right">14.0±0.0</td>
<td align="right">82.175</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">10</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.5424±0.0039</td>
<td align="right">13.1±0.3</td>
<td align="right">80.7834</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">10</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.5242±0.0000</td>
<td align="right">15.0±0.0</td>
<td align="right">49.138</td>
<td align="right">16</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.5140±0.0001</td>
<td align="right">22.0±0.0</td>
<td align="right">44.4659</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">32</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.5140±0.0001</td>
<td align="right">22.0±0.0</td>
<td align="right">44.4659</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">32</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>infmnist</code></th>
<td><code>kmeans</code></td>
<td align="right">0.4133±0.0015</td>
<td align="right">10.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.3774±0.0180</td>
<td align="right">10.0±0.0</td>
<td align="right">—</td>
<td align="right">1024</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.4838</td>
<td align="right">227.0</td>
<td align="right">81.1131</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.0017±0.0000</td>
<td align="right">2.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.4229</td>
<td align="right">13630.0</td>
<td align="right">7.29168</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.4721±0.0022</td>
<td align="right">101.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.4649</td>
<td align="right">1108.0</td>
<td align="right">65.7933</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.4540±0.0010</td>
<td align="right">404.0±0.0</td>
<td align="right">0.123936</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.4527±0.0000</td>
<td align="right">706.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.4482±0.0006</td>
<td align="right">512.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">512</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.4482±0.0006</td>
<td align="right">512.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">512</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>imagenet100</code></th>
<td><code>kmeans</code></td>
<td align="right">0.6255±0.0026</td>
<td align="right">100.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.6145±0.0027</td>
<td align="right">100.0±0.0</td>
<td align="right">—</td>
<td align="right">2048</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.7467</td>
<td align="right">7321.0</td>
<td align="right">6.45378</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.0014±0.0000</td>
<td align="right">2.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.7489</td>
<td align="right">26126.0</td>
<td align="right">2.22967</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.6028±0.0014</td>
<td align="right">101.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.6698±0.0000</td>
<td align="right">27290.0±0.0</td>
<td align="right">4.88323</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.6451±0.0017</td>
<td align="right">404.0±0.0</td>
<td align="right">0.1</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.6047±0.0000</td>
<td align="right">225.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.6120±0.0000</td>
<td align="right">225.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">256</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.6120±0.0000</td>
<td align="right">225.0±0.0</td>
<td align="right">0.1</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">256</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>imagenet1k</code></th>
<td><code>kmeans</code></td>
<td align="right">0.6691</td>
<td align="right">1000.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">10</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.5847±0.0010</td>
<td align="right">1000.0±0.0</td>
<td align="right">—</td>
<td align="right">1024</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.6148</td>
<td align="right">641.0</td>
<td align="right">37.3414</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.0000±0.0000</td>
<td align="right">2.0±0.0</td>
<td align="right">30</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.0643±0.0000</td>
<td align="right">4.0±0.0</td>
<td align="right">30</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.4380±0.0000</td>
<td align="right">101.0±0.0</td>
<td align="right">80.3399</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.5664</td>
<td align="right">1044.0</td>
<td align="right">30</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.4544±0.0014</td>
<td align="right">167.3±1.5</td>
<td align="right">30</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.5181±0.0000</td>
<td align="right">930.0±0.0</td>
<td align="right">30</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.5067±0.0000</td>
<td align="right">512.0±0.0</td>
<td align="right">30</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">512</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.5067±0.0000</td>
<td align="right">512.0±0.0</td>
<td align="right">30</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">512</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>covertype</code></th>
<td><code>kmeans</code></td>
<td align="right">0.1724±0.0191</td>
<td align="right">7.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.1338±0.0336</td>
<td align="right">7.0±0.0</td>
<td align="right">—</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.1806±0.0065</td>
<td align="right">44.4±1.1</td>
<td align="right">120</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.1892±0.0000</td>
<td align="right">48.0±0.0</td>
<td align="right">85.1012</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.1983±0.0000</td>
<td align="right">8.0±0.0</td>
<td align="right">62.2783</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.1892±0.0000</td>
<td align="right">48.0±0.0</td>
<td align="right">85.1012</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.1932±0.0000</td>
<td align="right">58.0±0.0</td>
<td align="right">90.9188</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.1918±0.0010</td>
<td align="right">54.0±0.0</td>
<td align="right">98.2725</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.1994±0.0000</td>
<td align="right">21.0±0.0</td>
<td align="right">203.175</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.2243±0.0000</td>
<td align="right">32.0±0.0</td>
<td align="right">88.9318</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">32</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.2243±0.0000</td>
<td align="right">32.0±0.0</td>
<td align="right">88.9318</td>
<td align="right">512</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">32</td>
<td align="right">—</td>
</tr>
<tr>
<th rowspan="11"><code>kddcup99</code></th>
<td><code>kmeans</code></td>
<td align="right">0.2877±0.2290</td>
<td align="right">5.0±0.0</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_kmeans</code></td>
<td align="right">0.4647±0.1314</td>
<td align="right">5.0±0.0</td>
<td align="right">—</td>
<td align="right">2048</td>
<td align="right">50</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dp_means</code></td>
<td align="right">0.5662</td>
<td align="right">185.0</td>
<td align="right">318.777</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">True</td>
</tr>
<tr>
<td><code>dc_dp_means</code></td>
<td align="right">0.0000±0.0000</td>
<td align="right">2.0±0.0</td>
<td align="right">0.5</td>
<td align="right">—</td>
<td align="right">50</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>p_dp_means</code></td>
<td align="right">0.5391±0.0000</td>
<td align="right">146.0±0.0</td>
<td align="right">70.8994</td>
<td align="right">—</td>
<td align="right">3</td>
<td align="right">—</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>pdc_dp_means</code></td>
<td align="right">0.1229±0.0000</td>
<td align="right">101.0±0.0</td>
<td align="right">0.5</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">5</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace</code></td>
<td align="right">0.5142±0.0000</td>
<td align="right">249.0±0.0</td>
<td align="right">316.449</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>dace_pdc_dp_means</code></td>
<td align="right">0.4840±0.0000</td>
<td align="right">35.0±0.0</td>
<td align="right">8583.81</td>
<td align="right">—</td>
<td align="right">100</td>
<td align="right">—</td>
<td align="right">4</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>minibatch_pdc_dp_means</code></td>
<td align="right">0.5900±0.0000</td>
<td align="right">364.0±0.0</td>
<td align="right">92.8859</td>
<td align="right">512</td>
<td align="right">50</td>
<td align="right">1</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>online</code></td>
<td align="right">0.6003±0.0000</td>
<td align="right">219.0±0.0</td>
<td align="right">0.5</td>
<td align="right">2048</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">256</td>
<td align="right">—</td>
</tr>
<tr>
<td><code>gemm_epoc</code></td>
<td align="right">0.6003±0.0000</td>
<td align="right">219.0±0.0</td>
<td align="right">0.5</td>
<td align="right">2048</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">256</td>
<td align="right">—</td>
</tr>
</tbody>
</table>

