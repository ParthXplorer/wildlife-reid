# core — retrieval foundation

Shared code that every version builds on. It turns the supplied features into a shortlist of candidate identities, verifies them with local keypoints, and learns two calibrated probabilities per query: *which known animal is this?* and *is it a new animal?*

Two early public submissions came from this stack alone. Global-descriptor retrieval scored **0.84148**, and adding RootSIFT verification with a gallery-support adjustment raised it to **0.85292**. In the final pipeline, both rankings are still computed and used as votes by [v2](../v2_rank_fusion/).

## What happens here

**1. Data and open-set episodes** (`dataset.py`, `episodes.py`, `harder_splits.py`)
Loads the 2,152-dimensional global descriptors, aligns them to image IDs and validates every input. Training *episodes* hide whole identities inside support bands so their photos become genuine `new_individual` queries. Eight episode recipes vary the unknown fraction (7–17%) and query fraction (18–29%) so the novelty model sees different class balances. `harder_splits.py` builds the nested development/confirmation panels, including *sparse* galleries that keep only 1–4 references and draw queries from the visually farthest half of an animal's sightings.

**2. Global retrieval** (`retrieval.py`)
For each query, a family of identity-level scores is computed against same-species gallery images: raw and mean-centred cosine, class prototypes, same-viewpoint similarity, viewpoint-adjusted centring, PCA and ridge scores from a gallery-only covariance, and query-to-query neighbour paths. Photo-level scores are pooled per identity (max, second-best, top-3 mean), so one animal cannot occupy several slots. The top **24 identities** form the shortlist.

**3. Local verification** (`sift_store.py`, `sift_match.py`, `sift_words.py`, `sift_pairs.py`)
SIFT descriptors are converted to **RootSIFT** (L1-normalise, then square root). Candidate pairs are matched as mutual nearest neighbours with ratio tests at 0.65/0.75/0.85/0.90. Duplicate keypoint locations are removed, then deterministic **similarity and affine RANSAC** count inliers, matched fraction and spatial coverage. A 32-word vocabulary gives bag-of-words and VLAD vectors that add four extra candidates from local appearance. Pair measurements are cached and computed in parallel.

**4. Learned rankers** (`model.py`, `sift_fusion.py`, `sift_fit.py`)
Each model is a pair: logistic regression plus a `HistGradientBoostingClassifier`, used alone or blended.
- The **identity ranker** scores (query, candidate) pairs from global and local evidence plus query-difficulty context.
- The **novelty model** predicts whether the query's animal is absent. Each episode is reweighted to a 50/50 class balance so the odds can be re-priced to any assumed share of new animals (fixed, shrunk or EM-estimated prior).
- An **edge model** scores query-to-query links.
- The **support adjustment** corrects for animals with many gallery photos collecting high similarities by chance.

**5. Selection and evaluation** (`evaluation.py`, `sift_evaluation.py`, `sift_episodes.py`, `run_sift.py`)
Configurations are chosen on development episodes under three scenarios: native, low (12–15%) and high (45–55%) share of unseen animals, weighted 0.6/0.2/0.2. The choice is then frozen and audited on a separate panel. `run_sift.py` runs the whole stage as subprocesses with controlled BLAS thread budgets.

## Development comparison

| Variant | MAP@5 | Known animals | Unknown animals |
|---|---:|---:|---:|
| Global branch | 0.9167 | 0.8822 | 0.9868 |
| Visual words + VLAD | 0.9151 | 0.8811 | 0.9849 |
| VLAD + ratio tests | 0.9223 | 0.8910 | 0.9860 |
| VLAD + gallery geometry | 0.9219 | 0.8933 | 0.9799 |
| **Selected equal-weight blend** | **0.9251** | **0.8963** | 0.9835 |

A visual vocabulary on its own slightly hurt. Descriptor ratio tests and geometric inliers helped known animals, and the blend kept the complementary global evidence.

## Files

| File | Role |
|---|---|
| `dataset.py` | Input loading, validation, open-set episode sampler, submission checks |
| `episodes.py` | Development / audit / final splits and cached retrieval episodes |
| `retrieval.py` | Global similarity family, identity pooling, shortlist, neighbour features |
| `model.py` | Identity, novelty and edge classifiers; prior adjustment |
| `evaluation.py` | MAP@5, scenario-weighted selection, cosine thresholds |
| `harder_splits.py` | Nested ordinary / sparse / larger-gallery panels |
| `sift_store.py` | Validates the SIFT archives and builds a memory-mapped RootSIFT store |
| `sift_match.py` | Mutual-NN ratio matching, similarity and affine RANSAC |
| `sift_words.py` | 32-word vocabulary, BoW and VLAD |
| `sift_episodes.py` | Expanded shortlists and the image pairs each episode needs |
| `sift_pairs.py` | Parallel, cached pair measurements |
| `sift_fusion.py`, `sift_fit.py` | Combine global and local evidence; fit models per mode |
| `sift_evaluation.py` | Development selection and paired evaluation for this stage |
| `run_sift.py` | Stage runner |

Modules import each other by plain name, so the stage runs with every source folder on `PYTHONPATH`. `run_pipeline.py` sets this up.
