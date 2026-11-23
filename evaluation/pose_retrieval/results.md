# Pose retrieval results

`evaluate_neighbor_vs_library_pose.py` draws one pose from the 200 nearest scenes and one pose from the whole library, and the neighbor is slightly closer to the query pose (mean gap −0.046, closer on 55.1% of photos). `evaluate_dpp_vs_neighbor_pose.py` draws one pose from the Greedy DPP top 5 and one pose from those same neighbors, and the DPP pose is farther from the query pose (mean gap 0.384, closer on 27.9% of photos). `evaluate_dpp_vs_neighbor_diversity.py` compares the mean pairwise pose distance of the Greedy DPP set of 5 with a random set of 5 from the same neighbors, and the DPP set is more diverse (mean gap 0.861, higher on 98.8% of photos).

Seed 0. Each query uses the 200 nearest scenes, with the query photo removed. Pose score is mean squared joint distance from the query pose. Lower is closer.

## Neighbor pose versus library pose

For each of 236,515 photos, the query pose was compared with one pose drawn at random from the 200 nearest scenes and with one pose drawn at random from the rest of the pose library. The distance is the mean squared joint distance, and a lower score is closer. The neighbor distance was 0.575 and the library distance was 0.621. The mean paired difference, neighbor minus library, was −0.046 (95% CI −0.050 to −0.042). A one-sided paired t-test rejected a mean difference of zero (t = −23.5, p ≈ 1.7 × 10⁻¹²²). The neighbor pose was strictly closer for 55.1% of photos (130,328 wins, 106,187 losses, no ties).

"Random neighbor" means one pose drawn from the similar-background set, after the query photo itself is removed. It does not mean the closest pose in that set. The t-test is about the average gap. The 55.1% is the separate count of how often the neighbor wins.

Five of 236,520 scenes had no saved pose and were skipped. The recorded means are `neighbor_mean` 0.5748555409611219, `library_mean` 0.6207581143391683, `neighbor_minus_library` −0.04590257337804642, and `neighbor_closer` 0.5510348180876478.

## Greedy DPP pose versus neighbor pose

Outputs are under `data/dpp_pose_similarity/`. Greedy DPP keeps 5 poses from the same 200 scenes. It spreads those poses apart and uses the FAISS score only as a relevance weight. It does not choose the pose closest to the query.

For each of 236,515 photos, the query pose was compared with one pose drawn at random from that Greedy DPP subset and with one pose drawn at random from the 200 nearest scenes. The DPP distance was 0.959 and the neighbor distance was 0.575. The mean paired difference, DPP minus neighbor, was 0.384 (95% CI 0.378 to 0.390). The DPP pose was strictly closer for 27.9% of photos (66,075 wins, 169,264 losses, 1,176 ties). A one-sided paired t-test of the claim that the DPP pose is closer does not support that claim (t = 131.6, p = 1). The interval lies above zero, so the DPP pose is farther from the query pose than a random neighbor.

The recorded means are `dpp_mean` 0.9594913839686416, `neighbor_mean` 0.5753308891473866, `dpp_minus_neighbor` 0.384160494821255, and `dpp_closer` 0.2793691732025453.

## Greedy DPP diversity versus a random subset

Outputs are under `data/retrieved_pose_diversity/`. Diversity is the mean pairwise pose distance inside a set of 5. Higher is more diverse. Both sets are drawn from the same 200 nearest scenes.

For each of 236,520 photos, Greedy DPP kept 5 poses from the 200 nearest scenes, and 5 poses were drawn at random from that same set. The DPP diversity was 1.443 and the random diversity was 0.581. The mean paired difference, DPP minus random, was 0.861 (95% CI 0.856 to 0.867). A one-sided paired t-test rejected a mean difference of zero (t = 308.0, p underflows to 0). The DPP set was strictly more diverse for 98.8% of photos (233,774 wins, 2,746 losses, no ties).

The recorded means are `dpp_mean` 1.44250375909597, `random_mean` 0.5811441499086384, `dpp_minus_random` 0.8613596091873356, and `dpp_higher` 0.9883899881616777.
