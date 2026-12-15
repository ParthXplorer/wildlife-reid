# v1 — Match graph · public MAP@5 0.88331

**Idea:** a weak whole-image resemblance should not stop a photo from being matched if its local markings agree. v1 proposes individual reference photos directly from local appearance, verifies image pairs with geometry, and lets query photos that match each other vote together.

| Comparison (same queries, same gallery) | Before (core) | v1 | Gain |
|---|---:|---:|---:|
| Confirmation panel, 2,057 queries | 0.64618 | 0.66665 | +0.02047 |
| Larger gallery, 557 queries | 0.83348 | 0.89045 | **+0.05697** |
| Public leaderboard | 0.85292 | 0.88331 | **+0.03039** |

On the confirmation panel the gain was +0.02493 for known animals and +0.00108 for unknown ones. The improvement comes almost entirely from finding the right gallery animal.

## How it works

**1. Residual visual kernel** — `visual_kernel.py`
About 252k RootSIFT descriptors from 1,100 gallery images train a larger dictionary. PCA reduces them to 48 partially whitened dimensions, and a **two-level vocabulary** (128 coarse × 64 fine cells) quantises them. Inside each visual word, normalised residuals describe local appearance: agreeing residual directions raise similarity, and very common words are down-weighted. The result is an image-to-image similarity that ignores overall pose.

**2. Match-graph features** — `match_graph_features.py`
A two-covariance linear metric is learned per species. Each query gets a local neighbourhood over gallery *and* other query photos, and geometry candidates are listed for RANSAC verification (measured by `core/sift_pairs.py`).

**3. Learned edges and propagation** — `match_graph_model.py`
A boosted pair classifier estimates whether two photos show the same animal. Its inputs are similarity margins, neighbourhood density, viewpoint agreement, SIFT inliers and coverage. Training uses identity-grouped folds, so every edge score is out-of-fold, and the final fit covers about **1.28M labelled pair occurrences**. Scores then move through the graph:
- direct query → gallery edges give evidence for a named identity;
- query → query links contribute when several unlabelled views agree on the same animal (model evidence only, never test labels);
- reciprocal links count more than one-way links.

**4. Fusion and selection** — `graph_trials.py`
An identity ranker and the novelty model turn graph evidence into a distribution over *known animals + new*. This is mixed with the support-adjusted core distribution at a nominal graph weight of **0.55**, gated by how much gallery support the candidate has. The setting was chosen on development queries only. It was then frozen and evaluated once on the confirmation and larger-gallery panels, with paired intervals that resample whole animals.

The selected hyper-parameters are in [`settings/graph_selection.json`](../settings/graph_selection.json).

## Files

| File | Role |
|---|---|
| `visual_kernel.py` | PCA-whitened RootSIFT, two-level vocabulary, residual similarity |
| `match_graph_features.py` | Linear metric, local gallery + query graph, geometry candidates |
| `match_graph_model.py` | Out-of-fold edge classifier, graph propagation, candidate ranker |
| `graph_trials.py` | Graph/core fusion, development selection, paired evaluation, CSV export |
