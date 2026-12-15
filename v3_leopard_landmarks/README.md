# v3 — Leopard landmark votes · public MAP@5 0.88734

**Idea:** a leopard's rosettes produce keypoints that are distinctive to that one animal. If enough query keypoints match a candidate *clearly better than they match any rival animal*, and they are spread across the body, that candidate should move up, even to rank 1.

Unlike v2, v3 is allowed to change first guesses. It changed **43 of 2,791** test rankings, including **16 first guesses**, for a public gain of **+0.00333** over v2. The total gain over v1 was +0.00403.

<p align="center"><img src="../assets/v3_test_changes.png" width="72%" alt="Breakdown of the 43 test rankings changed by v3"></p>

## Choosing the experiment

Four families of changes were searched against v2 on 1,252 development queries. The objective weighted ordinary, sparse and mixed panels 0.35/0.25/0.40, penalised losses in hard conditions, and stress-tested unseen-animal shares of 20% and 45%.

<p align="center"><img src="../assets/experiment_search.png" width="88%" alt="Development MAP@5 change for every setting in four experiment families"></p>

- **Within-list calibration (31 settings)** and **alternative gallery retrieval (53)**: nothing beat v2.
- **Encounter frequency (52)**: +0.00253 in development, then −0.00155 on a new 915-query mixed gallery. Rejected.
- **Class-level SIFT votes (25)**: +0.00213 in development. Selected.

**Why only leopards?** On the historical comparison the rule improved 16 leopard rankings and hurt 1. For hyenas it improved 1 and hurt 4. The leopard-only restriction was fixed *before* the final 692-query check was evaluated.

## The landmark rule

<p align="center"><img src="../assets/landmark_vote.png" width="70%" alt="Vote strength as a function of the best-to-rival distance ratio"></p>

1. **Candidates.** The first 12 v2-anchored labels, up to 3 more animals from the SIFT kernel, and `new_individual`. For each named animal, up to **3 reference photos** are picked by SIFT and global similarity.
2. **One vote per keypoint.** Keep one query descriptor per rounded location. Find its closest descriptor in each candidate animal. The *winner* is the closest animal and the *rival* is the best different animal:
   `vote = 1 − √(d_best / d_rival)`
   This compares animals, not two photos of the same animal. A second statistic replaces the winner's best photo with its second-best, checking that another sighting agrees.
3. **Spatial gate.** The query's keypoint extent is split into a **4×4 grid**, with capped evidence per cell so repeated texture cannot dominate. A winner needs at least two votes above 0.18 and support in at least two cells above 0.12.
4. **Update.** The winner's lead over the runner-up (clipped at 4) is multiplied by **0.5** and added to its v2 log-score, or by 0.5 × 0.45 if it is already in the top two. All candidates are then re-sorted, and `new_individual` keeps its score but can be overtaken.

The main failure mode follows from step 4: a visually similar gallery leopard can displace a correct `new_individual`.

## Results

<p align="center"><img src="../assets/v3_paired_gains.png" width="85%" alt="v3 minus v2 MAP@5 with 95% confidence intervals"></p>

On the final descriptor check (692 queries, 151 animals, 81 unknown queries), two rankings improved and one got worse: an unseen leopard dropped from rank 1 to rank 2. The 95% interval, from 4,000 resamples of whole animals, is **−0.00208 to +0.00215**. The evidence supports using the rule selectively, but the size of the gain on new encounters is uncertain.

## Files

| File | Role |
|---|---|
| `replay_submission.ipynb` | **Start here.** Exact replay from frozen measurements: experiment grids, paired evaluation, validated export of `submissions/v3_submission.csv` (SHA-256 checked) |
| `frozen/measurements.zip` | v2 ranks, calibrated candidate scores and 10 landmark statistics per candidate for every panel and the test set; experiment grids |
| `final_export.py` | Full-rebuild endpoint: recomputes the v1/v2 rankings, runs the landmark measurement on the real descriptors in parallel, writes all three submissions |
| `descriptor_check.py` | The final 692-query panel, excluding earlier selection queries and using never-scored photos first |
| `last_confirmation.py` | The 915-query mixed gallery with a higher share of new animals |
| `paired_panels.csv` | Per-panel paired results written by the notebook |
