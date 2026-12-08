# The method

This section is the formal statement of the method. Read it when you need to know exactly what a number in the outputs means; you can run AMTAL without it. The steps, in order:

1. **Region-set values:** each cell's methylation in every region set, with the cell's own level removed.
2. **Preparing a table:** the values are scaled and clipped, and the removed factors are subtracted.
3. **Pseudogroups:** k-means clusters of the prepared values' leading principal components.
4. **Templates:** per fold, the patterns in which the pseudogroups differ over the bins, kept where the two folds agree.
5. **Coefficients:** each cell is fitted on the model of the fold it is not in.
6. **The final embedding:** the coefficients, prepared like the region-set values.

Symbols: $\sigma(x) = 1/(1 + e^{-x})$ is the logistic function and logit its inverse. $m$ counts methylated calls and $n$ calls.

**Region-set values.** For cell $i$ and region set $r$, with $m_{ir}$ methylated calls of $n_{ir}$, let $q_{ir} = \sigma(a_r + h_i)$, where $a_r$ is the region-set intercept and $h_i$ the cell's region-set level. The value is

$$x_{ir} = \frac{m_{ir} + 5\,q_{ir}}{n_{ir} + 5} - q_{ir}.$$

The cell's level is removed on the logit scale and its pattern kept on the fraction scale.

- **Fitting.** The $a_r$ are fitted together with the train cells' intercepts on the train cells. The fit uses the binomial likelihood, with a normal prior on each $a_r$ that stands for 20 pseudocounts at the train cells' overall fraction. Each cell's $h_i$ is then fitted with the $a_r$ fixed.
- **Not the `level` column.** $h_i$ is not the cell's level $c_i$ of "Coefficients" below, the `level` column of cells.tsv. $c_i$ is fitted against a model's bin intercepts, $h_i$ against the region-set intercepts. $h_i$ is stored only in the region_embedding stage, as `cell_levels.npy`.

**Preparing a table** (both embeddings). Three steps:

1. Each column is centered, divided by its standard deviation over the train cells and clipped at ±10. A column with no spread over the train cells is set to 0.
2. For the final embedding, each column is then multiplied by $\max(\rho_k, 0)^{p}$, where $\rho_k$ is the template's fold agreement ("Templates" below) and $p$ is `agreement_power`.
3. Last, the removed factors are subtracted ("How the correction works" in [Describing your experiment](experiment.md)). Within each block (`fit_within`), the means of the fitting cells sharing each combination of kept and removed values are fitted by least squares, unweighted, as kept terms plus removed terms. Every cell has its removed terms' effects subtracted. The run stops if a removed term cannot be told apart from the kept ones.

**Pseudogroups** are the k-means clusters (10 starts, seeded) of the first `region_set_pcs` principal components of the prepared region-set values. The principal components are exact up to 5,000 region sets; above that, AMTAL uses scikit-learn's iterative ARPACK solver.

**Templates.** Within each fold, let $m_{jg}$ and $n_{jg}$ be the calls of pseudogroup $g$ in bin $j$ (summed over the fold's train cells), and $w_j$ the bin's reference CGs. A bin has at least 1 reference CG, because a window is made of CGs, and a `bin_bp` tile of whole windows.

1. **Intercepts.** Bin and pseudogroup intercepts are fitted as $\operatorname{logit} q_{jg} = b_j + d_g$, by binomial likelihood with a normal prior on each $b_j$. The prior has mean $\operatorname{logit} p_0$ ($p_0$ the fold's overall fraction) and variance $4/20$, the inverse of the curvature of 20 pseudocounts at $p_0$ taken at $q = 0.5$ ($20 \times 0.5 \times 0.5 = 20/4$). The $d_g$ are centered.
2. **Residuals.** The residuals are $R_{jg} = (m_{jg} + 5 q_{jg})/(n_{jg} + 5) - q_{jg}$. The centred residuals $\tilde R_{jg} = R_{jg} - \sum_{j'} w_{j'} R_{j'g} / \sum_{j'} w_{j'}$ have each pseudogroup's $w$-weighted mean over the bins subtracted. Then $A = \operatorname{diag}(\sqrt{w})\,\tilde R$, one per fold: $A_0$, $A_1$.
3. **Directions.** The directions $V$ are the eigenvectors of $A_0^\top A_0 + A_1^\top A_1$ (both folds), largest first. There are up to `max_templates` of them, at most half the number of pseudogroups $G$, and at most $G - 1$. The last limit is there because the bin intercepts leave each bin's residuals summing to about 0 over the pseudogroups, so the last direction holds little.
4. **Fold agreement.** The fold agreement $\rho_k$ of direction $k$ is the cosine of $A_0 v_k$ and $A_1 v_k$ ($v_k$ the $k$-th column of $V$). Directions with $\rho_k$ of at least `agreement_min` are kept, and the most agreeing one always. The kept directions are the templates.
5. **Loadings.** Each fold's loadings are $L = \tilde R\,V_{\text{kept}}$, with that fold's centred residuals. A fold's model is its loadings and its bin intercepts $b_j$.

**Coefficients.** Cell $i$ is fitted on the model of the fold it is not in, over the bins it covers. Its level $c_i$ solves $\sum_j n_{ij}\,\sigma(b_j + c_i) = \sum_j m_{ij}$, and its coefficients $z_i$ minimize

$$\sum_j n_{ij}\Big(\frac{m_{ij}}{n_{ij}} - \sigma(b_j + c_i) - \sum_k z_{ik} L_{jk}\Big)^2 + \lambda \sum_k s_k^2 z_{ik}^2,$$

where $s_k$ is the standard deviation of the loadings of template $k$ over all bins and $\lambda$ is `ridge`.

**Cross-fitting.** This paragraph says which cells' calls enter which part of a cell's model.

- **From the other fold only:** a cell's bin intercepts $b_j$ and loading values $L_{jk}$, fitted from the other fold's profiles.
- **From both folds:** the directions $V$ and which templates are kept (from $A_0^\top A_0 + A_1^\top A_1$ and the agreement), and the pseudogroups, clustered on all train cells.
- **A train cell's own calls** therefore enter its model through the directions, the kept set and its pseudogroup's membership, though not through the per-bin values it is scored with. They can also enter the window breaks, which are placed from the pooled calls of up to 20,000 train cells of both folds (one cell's share is about 1/20,000).
- **Test and holdout cells** enter no part of the model.

**The final embedding** is the prepared coefficients, one axis per kept template (no PCA).

**Clusters** are the final embedding's k-means clusters, fitted on the train cells and applied to every cell. They are named `c1`, `c2`, … by their size among the train cells, largest first, so test and holdout cells never rename a cluster.
