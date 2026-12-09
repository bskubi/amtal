# The method

## Premise

**Fine detail in sparse cells:** We assume that cell-type specific features of the methylome have a detailed structure, down to the level of hundreds of base pairs. However, high-throughput methylation assays like sciMET obtain sparse (~1%) coverage.

**Downsides of coarse binning:** Some embedding methods handle this problem by averaging methylation over coarse windows (often ~50kb resolution), which still produces a large number of potentially noisy features (~50k features in mouse or human at 50kb resolution), while also blurring away the useful details of the methylome. Each feature may be informed by only a few observations.

**Introducing AMTAL:** We have devised a method, Annotation-guided Methylation Template Axes for Left-out cells (AMTAL), that avoids these problems. We learn detailed patterns of methylation, called "methylation templates," based on a preliminary clustering step. This allows us to find templates at approximately 200bp resolution that capture the methylome's intricate cell-type-specific patterns. When we fit single cells to these templates, all of a cell's observations contribute to its combined fit to a relatively small number of templates. The fit coefficients, after some post-processing, become the cell's embedding. 

**Main steps:**

1. **Pseudogroup step**: Cluster cells into "pseudogroups" using a small number of features each covering many CGs, so even sparse cells have adequate coverage.
2. **Template learning step**: Pool pseudogroup methylation in windows of ~200bp and find SVD-based "methylation-templates" in the pseudogroup x window matrix.
3. **Fitting step**: Fit single cells to the methylation templates, so that all calls in the cell contribute to the fit. The fitting coefficients, after post-processing, are the cell's embedding coordinates.

**Relative methylation:** It's important to know that **AMTAL identifies patterns of *relative* hyper- and hypo-methylation** with respect to both the pseudogroup/cell and region-set/bin. A cell type or bin that is typically hypomethylated will have those main effects removed prior to template learning and fitting. A positive value means that the cell x bin is hypermethylated with respect to what's typical for that cell over all bins, and for that bin over all cells. These patterns of relative methylation over the genome are the methylation templates that the method finds.

**Defining region sets:** Any pooling-based embedding method, including AMTAL, faces a problem of deciding which CGs to combine into a single feature. AMTAL's pooling can be guided by pre-existing data sources, such as ATAC-seq and RNA-seq. We provide tools to help turn such pre-existing data sources into features AMTAL can use to guide its pseudogroup step.

**Removing nuisance factors:** Many experiments have nuisance factor labels, as well as labels expected to reflect biology that may be partly correlated with nuisance. AMTAL provides a system to fit nuisance and biological factors together, then remove only the nuisance factors.
## Method

### Before embedding

#### Defining region sets
#TODO
#### Feature tree
#TODO
### Embedding

Note:
+ $\sigma(x) = 1/(1 + e^{-x})$ is the logistic function. Logit is its inverse.
+ A "call" is a binary "methylated or unmethylated" status for a single CG. Each CG has two cytosine positions, one on each strand, and all observations for both cytosines are pooled for the CG. A CG observed multiple times in a single cell is ignored if it had mixed methylation. $n$ is the total number of 100% methylated and 100% unmethylated calls, and $m$ is the count of 100% methylated calls.
+ Cells are split into train, test, and holdout groups. Many fitting steps are run only on the train cells. The groups are read from the cells table's [`split`](settings.md#design-the-experiment) column.

+ Cells are also split into two folds as a denoising and cross-fitting technique. The folds are read from the cells table's [`fold`](settings.md#design-the-experiment) column.

+ Some steps are similar to one another. We keep the language as similar as possible to keep the similarities obvious. 

#### 1. Pseudogroup step

**Cell x region set interaction effects:** The goal of this step is to produce a matrix of cell x region set interaction effects. Let $h_i$ be the main effect for cell $i$ and $a_r$ the main effect for region set $r$. Then $q_{ir} = \sigma(a_r + h_i)$ is the expected value under a binomial likelihood, and the residual $x_{ir}$, which estimates the interaction effect, is:

$$x_{ir} = \frac{m_{ir} + 5\,q_{ir}}{n_{ir} + 5} - q_{ir}$$

Details:
+ $x_{ir}$ also shrinks observed methylation $\frac{m_{ir}}{n_{ir}}$ toward the expected value $q_{ir}$ with 5 pseudocounts.
+ $a_r$ and $h_i$ are fit by alternating Newton steps. The region set effects $a_r$ are fit on the train cells only, using a Normal prior corresponding to 20 pseudocounts at the methylation level pooled over all the training cells' calls in the region sets. $h_i$ is fit with no prior on all the cells.

<details>
<summary>Code: region-set values and their main effects</summary>

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: region_set_values
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: fit_intercepts
```

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: cell_intercepts
```

</details>

**Scale and clip:** Columns of the interaction effects table are z-scored using each column's mean $\mu_r$ and standard deviation $s_r$ over the training cells, then clipped to $\pm10$ standard deviations: $z_{ir} = \operatorname{clip}\big((x_{ir} - \mu_r)/s_r,\,-10,\,10\big)$. Columns that are constant over the training cells are set to 0.

<details>
<summary>Code: scale and clip</summary>

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: scale
```

</details>

**Remove nuisance effects:** Experiments can declare biological and nuisance factors. The scaled interaction effects $z_{ir}$ are fit with an additive model of the kept and removed factors. One model is fit per region set. Nuisance factor fitted effects are subtracted from $z_{ir}$. Biological factors are not removed.

Details:
+ Instead of fitting over the cells, the cells having matching factors are averaged, and the factor effects are fit such that each combination of factor values makes an equal contribution to the fit. For region set $r$ and combination $u$, the average $\bar z_{ur}$ is modelled as $\sum_F \beta_{Fr}(u) + \sum_G \gamma_{Gr}(u)$ and fit by ordinary least squares over the combinations. Here $\beta_{Fr}(u)$ is the effect of kept factor $F$ at $u$'s value of that factor, and $\gamma_{Gr}(u)$ is the effect of nuisance factor $G$ at $u$'s value of that factor. Cell $i$'s corrected value is $\tilde z_{ir} = z_{ir} - \sum_G \gamma_{Gr}(i)$, using the effects at cell $i$'s own factor values.
+ Biological (kept) factors are the cells table columns listed in [`keep`](settings.md#design-the-experiment). Nuisance (removed) factors are the columns listed in [`remove`](settings.md#design-the-experiment).
+ [`fit_on`](settings.md#design-the-experiment) can restrict which training cells the factor effects are fit on. Every cell is still corrected.

+ Factor effects are fit on the training cells, but removed from all cells.
+ Some designs need factor effects to be fit within subsets of cells. Such a subset of cells is termed a [`fit_within`](settings.md#design-the-experiment) block.
+ AMTAL currently only supports categorical experimental design factors in this step.

<details>
<summary>Code: removing nuisance effects</summary>

```{literalinclude} ../src/amtal/method/correction.py
:pyobject: fitting_cells
```

```{literalinclude} ../src/amtal/method/correction.py
:pyobject: BlockFit
```

```{literalinclude} ../src/amtal/method/correction.py
:pyobject: Correction
```

</details>

**Cluster into pseudogroups:** PCA is run on the matrix of residuals with nuisance effects removed. Cells are clustered into pseudogroups by their embedding on the leading components.

Details:
+ PCA and K-means are fit on the train cells and applied to all cells. Cells are assigned to the nearest cluster center by Euclidean distance.
+ The number of pseudogroups ([`pseudogroups`](settings.md#method-the-free-settings-of-the-method), 300 by default) and the number of leading components ([`region_set_pcs`](settings.md#method-the-free-settings-of-the-method), 30 by default) are tuneable.

+ K-means is run with 10 starts, seeded by [`seed`](settings.md#run-where-and-how).

+ PCA is exact up to 5,000 region sets. If there are more than 5,000 region sets, we use scikit-learn's ARPACK iterative solver.

<details>
<summary>Code: PCA and k-means</summary>

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: pca
```

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: kmeans
```

</details>

#### 2. Template learning step

**Pseudogroup x bin matrix:** Within each of the two folds, let $m_{gj}$ be the methylated calls and $n_{gj}$ the total calls for pseudogroup $g$ in bin $j$, and $w_j$ the number of reference CGs in the bin.


Details:
+ By default, bins are 200bp tiles restarted at adaptive methylation changepoints ([Adaptive windows](adaptive-windows.md)). The tile size and the changepoint rule are set in [`[windows]`](settings.md#windows-the-calls-caches-windows). Setting [`bin_bp`](settings.md#method-the-free-settings-of-the-method) pools these windows into larger tiles. 

+ The pseudogroup x bin matrix is built from train cells only.
+ Only bins containing at least 1 reference CG are used.

**Pseudogroup x bin interaction effects:**  The goal of this step is to produce a per-fold matrix of pseudogroup x bin interaction effects. For each fold, let $d_g$ be the main effect for pseudogroup $g$ and $b_j$ the main effect for bin $j$. Then $q_{gj} = \sigma(b_j + d_g)$ is the expected value under a binomial likelihood, and the residual $R_{gj}$, which estimates the interaction effect, is:

$$R_{gj} = \frac{m_{gj} + 5\,q_{gj}}{n_{gj} + 5} - q_{gj}$$

Details:
+ $R_{gj}$ also shrinks observed methylation $\frac{m_{gj}}{n_{gj}}$ toward the expected value $q_{gj}$ with 5 pseudocounts.
+ $b_j$ and $d_g$ are fit by alternating Newton steps separately within each fold. The bin effects $b_j$ are fit using a Normal prior corresponding to 20 pseudocounts at the fold's pooled genome-wide methylation level over all pseudogroups and bins. $d_g$ is fit with no prior, then centered to mean 0.

<details>
<summary>Code: bin and pseudogroup main effects, residuals</summary>

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: fit_intercepts
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: _residuals
```

</details>

**Centered, weighted residuals:** Subtract the $w$-weighted mean over the bins from each pseudogroup residual: $\tilde R_{gj} = R_{gj} - \sum_{j'} w_{j'} R_{gj'} / \sum_{j'} w_{j'}$. Then $A = \tilde R\,\operatorname{diag}(\sqrt{w})$ scales each bin's column by $\sqrt{w_j}$, one per fold: $A_0$, $A_1$.

**Directions:** Let the directions $V$ be the eigenvectors of the pseudogroups x pseudogroups matrix $A_0 A_0^\top + A_1 A_1^\top$, ordered by eigenvalue, largest first. Equivalently, they are the left singular vectors of the stacked matrix $[A_0\ A_1]$. Each direction is a set of weights over the $G$ pseudogroups.


Details:
+ The number of directions is the smallest of the config option [`max_templates`](settings.md#method-the-free-settings-of-the-method) (400 by default), $G/2$ rounded down, and $G - 1$, where $G$ is the number of pseudogroups. The $G - 1$ limit is because the bin main effects leave each bin's residuals summing to near 0 over the pseudogroups, so the last direction is unimportant.

**Methylation templates:** The fold agreement $\rho_k$ of direction $k$ is the cosine similarity of $A_0^\top v_k$ and $A_1^\top v_k$, with $v_k$ the $k$-th column of the directions matrix $V$. Directions with $\rho_k$ of at least [`agreement_min`](settings.md#method-the-free-settings-of-the-method) are retained in the kept directions matrix $V_{\text{kept}}$. The methylation templates for a fold are $L = \tilde R^\top V_{\text{kept}}$, a bins x templates matrix with entries $L_{jk}$.

Details:
+ The direction with the highest $\rho_k$ is always kept, even if none reach [`agreement_min`](settings.md#method-the-free-settings-of-the-method).
+ The **model** for a fold is its bin main effects $b_j$ and its methylation templates $L$.

<details>
<summary>Code: centering, directions, fold agreement and templates</summary>

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: fit
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: _centre_part
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: _gram_part
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: _agreement_part
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: _loadings_part
```

</details>

#### 3. Fitting step

**Fitting cells to methylation templates.** Cell $i$ is cross-fitted on the model of the fold it does not belong to. Let $m_{ij}$ be the methylated calls and $n_{ij}$ the total calls for cell $i$ in bin $j$. Its level $c_i$ solves $\sum_j n_{ij}\,\sigma(b_j + c_i) = \sum_j m_{ij}$. Its coefficients $z_i$ minimize:


$$\sum_j n_{ij}\Big(\frac{m_{ij}}{n_{ij}} - \sigma(b_j + c_i) - \sum_k z_{ik} L_{jk}\Big)^2 + \lambda \sum_k s_k^2 z_{ik}^2,$$

with $s_k$ the standard deviation of the loadings of template $k$ over all bins, and $\lambda$ is the [`ridge`](settings.md#method-the-free-settings-of-the-method) hyperparameter. The $z_{ik}$ are the coefficients that, after the post-processing below, become the final embedding for cell $i$.

Detail:
+ $c_i$ is found by Newton steps, stopping when $c_i$ changes by less than $10^{-10}$. The root is kept inside an interval that narrows at every step. A Newton step that would land outside that interval is replaced by the interval's midpoint.
+ Only bins that have calls are included in the fit.

<details>
<summary>Code: a cell's level and coefficients</summary>

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: cell_level
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: coefficients
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: ridge_solve
```

```{literalinclude} ../src/amtal/method/templates.py
:pyobject: ridge_penalty
```

</details>

**Scale, clip, and scale by fold agreement:** Columns of the cell coefficients table are z-scored using each column's mean $\mu_k$ and standard deviation $t_k$ over the training cells, then clipped to $\pm10$ standard deviations. Columns that are constant over the training cells are set to 0. Finally, each column $k$ is multiplied by a power of fold agreement for direction $k$: $e_{ik} = \operatorname{clip}\big((z_{ik} - \mu_k)/t_k,\,-10,\,10\big)\,\max(\rho_k, 0)^{p}$, with $p$ the [`agreement_power`](settings.md#method-the-free-settings-of-the-method) setting (0.75 by default). This sets column $k$ to 0 if the corresponding direction has negative or 0 agreement.

<details>
<summary>Code: scaling, weighting and correcting the coefficients</summary>

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: prepare
```

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: agreement_weight
```

```{literalinclude} ../src/amtal/method/embedding.py
:pyobject: weigh
```

</details>

**Remove nuisance effects:** Experiments can declare biological and nuisance factors. The scaled and weighted coefficients $e_{ik}$ are fit with an additive model of the kept and removed factors. One model is fit per template. Nuisance factor fitted effects are subtracted from $e_{ik}$. Biological factors are not removed.


Details:
+ Instead of fitting over the cells, the cells having matching factors are averaged, and the factor effects are fit such that each combination of factor values makes an equal contribution to the fit. For template $k$ and combination $u$, the average $\bar e_{uk}$ is modelled as $\sum_F \beta_{Fk}(u) + \sum_G \gamma_{Gk}(u)$ and fit by ordinary least squares over the combinations. Here $\beta_{Fk}(u)$ is the effect of kept factor $F$ at $u$'s value of that factor, and $\gamma_{Gk}(u)$ is the effect of nuisance factor $G$ at $u$'s value of that factor. Cell $i$'s corrected value is $\tilde e_{ik} = e_{ik} - \sum_G \gamma_{Gk}(i)$, using the effects at cell $i$'s own factor values.

+ Factor effects are fit on the training cells, but removed from all cells.
+ Some designs need factor effects to be fit within subsets of cells. Such a subset of cells is termed a [`fit_within`](settings.md#design-the-experiment) block.
+ AMTAL currently only supports categorical experimental design factors in this step.

**Cell embedding:** After removing nuisance effects, the transformed coefficients for cell $i$, $\tilde e_{ik}$, are the embedding coordinates for the cell.

Details:
+ There is one coefficient per kept template.


