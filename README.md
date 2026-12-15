# Open-Set Wildlife Re-Identification

**Identifying individual spotted hyenas and leopards — and recognising animals that have never been seen before — with a classical ML pipeline.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white)
![Public MAP@5](https://img.shields.io/badge/public%20MAP%405-0.88734-257de0)
![No deep training](https://img.shields.io/badge/deep%20training-none-555)

Given a photo of a hyena or leopard, the system returns five ranked guesses drawn from a catalogue of **550 known individuals** plus the label `new_individual`. It uses no end-to-end deep training. It combines supplied global descriptors with RootSIFT keypoint matching, geometric verification, boosted pair classifiers, a query-neighbour graph and calibrated novelty detection. Across successive submissions, public **MAP@5 rose from 0.841 to 0.887**.

<p align="center">
  <img src="assets/leaderboard.png" width="88%" alt="Public MAP@5 across submissions: 0.84148, 0.85292, v1 0.88331, consensus 0.87923, v2 0.88401, v3 0.88734">
</p>

This repository keeps the three versions that mattered. Each folder has its own README explaining what changed and why.

| Version | Idea | Public MAP@5 | Gain |
|---|---|---:|---:|
| [**v1 · Match graph**](v1_match_graph/) | Verify image pairs with local geometry and let similar query photos vote for one another through a learned graph | 0.88331 | +0.0304 over the SIFT baseline |
| [**v2 · Rank fusion**](v2_rank_fusion/) | Keep v1's first guess; rerank the alternatives using earlier models, reciprocal neighbours and gallery abundance | 0.88401 | +0.0007 |
| [**v3 · Leopard landmark votes**](v3_leopard_landmarks/) | Let distinctive rosette keypoints that beat the strongest rival animal promote a leopard identity | **0.88734** | +0.0033 |

---

## The problem

Each test sighting must be matched against labelled gallery photos of the same species. Many photos can belong to one animal, and some test animals are absent from the gallery entirely: for those, the correct answer is `new_individual`.

| Species | Gallery images | Gallery animals | Test images | Median images per animal |
|---|---:|---:|---:|---:|
| Spotted hyena | 1,912 | 205 | 1,217 | 6 |
| Leopard | 5,251 | 345 | 1,574 | 3 |
| **Total** | **7,163** | **550** | **2,791** | — |

<p align="center">
  <img src="assets/catalogue_support.png" width="80%" alt="Gallery photographs per identity for hyenas and leopards">
</p>

Support is very uneven. An animal with hundreds of photos gets many chances to match a query by accident, while a single reference photo cannot show every viewpoint. Much of the design deals with this imbalance.

**Metric: MAP@5.** Each query has one correct label. A query scores 1, 1/2, 1/3, 1/4 or 1/5 depending on where that label appears in the top five, and 0 if it is absent. Moving a correct answer from rank 2 to rank 1 is worth 0.5 on that image, and a wrong promotion to rank 1 can cancel out several small gains lower in the list.

## Pipeline

```mermaid
flowchart LR
    A["Query photo<br/>(2,152-d global descriptor<br/>+ SIFT keypoints)"] --> B

    subgraph core["core/ — retrieval foundation"]
        B["Global retrieval<br/>cosine · centred · prototype ·<br/>view-aware · ridge/PCA scores"] --> C["24-identity shortlist<br/>+ VLAD candidates"]
        C --> D["RootSIFT matching<br/>ratio tests · similarity &<br/>affine RANSAC"]
        D --> E["Boosted identity ranker<br/>+ novelty model<br/>+ support adjustment"]
    end

    subgraph v1["v1 — match graph"]
        F["Residual visual kernel<br/>(128×64 two-level vocabulary)"] --> G["Learned image-pair<br/>edge classifier"]
        G --> H["Query-neighbour graph<br/>propagation"]
    end

    subgraph v2["v2 — rank fusion"]
        I["Lock first guess &<br/>new_individual slot"] --> J["Votes from earlier models<br/>+ reciprocal peers<br/>+ abundance prior"]
    end

    subgraph v3["v3 — leopard landmarks"]
        K["Per-keypoint vote vs.<br/>strongest rival animal"] --> L["4×4 spatial gate<br/>→ promote winner"]
    end

    E --> F
    E --> H
    H --> I
    J --> K
    L --> M["Top-5 labels<br/>incl. new_individual"]
```

## Validation

There is no labelled test set to tune on, so every decision was made on **simulated open-set episodes** built from the training data. Whole animals are removed from a gallery so their photos become genuine `new_individual` queries, while at least one reference stays for every known animal. Several gallery designs stress different failure modes: ordinary held-out photos, *sparse* galleries that keep only 1–4 references and query from the visually farthest half of an animal's sightings, larger galleries, and mixed panels with a higher share of unseen animals.

Choices were made on development panels and then checked once on panels built later. Comparisons are paired (same queries, same gallery), and confidence intervals resample **whole animals** within each species so related photos stay together.

<p align="center">
  <img src="assets/v3_paired_gains.png" width="85%" alt="v3 minus v2 MAP@5 with 95% confidence intervals across seven validation panels">
</p>

## Repository layout

```
wildlife-reid/
├── core/                    retrieval, RootSIFT matching, learned rankers, episodes, evaluation
├── v1_match_graph/          visual kernel, match-graph features and edge model, graph fusion
├── v2_rank_fusion/          consensus model, rank-aggregation rules, robustness panels
├── v3_leopard_landmarks/    landmark votes, final export, replay notebook + frozen measurements
├── settings/                frozen hyper-parameters chosen on development panels
├── submissions/             the scored v2 and v3 CSV files
├── scripts/make_figures.py  regenerates everything in assets/
└── run_pipeline.py          full rebuild from the competition features
```

## Reproducing the results

```bash
pip install -r requirements.txt
```

**1. Exact replay (seconds, no competition data needed).** Open [`v3_leopard_landmarks/replay_submission.ipynb`](v3_leopard_landmarks/replay_submission.ipynb) and run all cells. It loads frozen candidate scores and landmark statistics, applies the v3 rule, recomputes the paired validation results above, and writes `submissions/v3_submission.csv`. A SHA-256 check confirms the file is **byte-identical** to the one scored at 0.88734.

**2. Full rebuild (hours, ~10 GB disk).** With the competition's global features and SIFT archives:

```bash
python run_pipeline.py --data reid_student_data_main.zip --sift path/to/sift_archives
```

This trains every model from scratch and writes `submission_v1.csv`, `submission_v2.csv` and `submission_v3.csv`. The recorded rebuild matched the v1 file byte for byte and every v2 and v3 first guess. Lower ranks differed for 106 v2 and 105 v3 queries, so the leaderboard scores belong to the files in `submissions/`.

## Takeaways

- **Local geometry beats more global features.** The biggest single jump (+0.030) came from verifying pairs with RootSIFT + RANSAC and propagating matches through a query graph, not from better global descriptors.
- **Protect confident predictions.** v2 can only touch ranks 2–5, which caps both its gains and its risk.
- **Species-specific rules can be justified.** Leopard rosettes give distinctive keypoints; the same landmark rule hurt hyena rankings, so v3 applies it only to leopards. This was decided before the final check panel was evaluated.
- **Small changes are hard to measure.** v3 changed only 43 of 2,791 test rankings. Its gain on the final 692-query check had a 95% interval that spans zero, so the improvement is real on the leaderboard but uncertain in size.

## Tech

Python · NumPy · SciPy · pandas · scikit-learn (HistGradientBoosting, logistic regression, MiniBatchKMeans) · RootSIFT matching and RANSAC implemented in NumPy · Matplotlib
