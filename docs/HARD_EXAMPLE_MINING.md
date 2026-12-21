# Review prioritization

For each eligible frame average channel MSE across all forecasts reaching it. Transform this residual r to r/(1+r). The other signals are mean confidence deficit, category-set Jaccard distance, fraction of newly initialized tracks and invalid-schema indicator. Empty detections have zero confidence deficit and zero births. Invalid semantic outputs use the empty set and an explicit penalty. Default weights are 3,1,2,1,2. Divide the weighted sum by total weight. This score is bounded, not a calibrated error probability.

Rank only targets with observed residuals. Exclude the context prefix. Training rankings are in-sample and may understate errors. The held queue is for measurement only. Aggregate results at ceil(budget × eligible count). An error means at least one extra or missed projected object after class-aware matching at IoU 0.5. This proxy conflates projection errors, detector mistakes and legitimate occlusions. It does not measure every tracking or semantic mistake.

For E erroneous frames out of N, the exact expected random hit count at k draws is kE/N. Enrichment is (hits/k)/(E/N). Report null if E is zero. Tune weights on validation or separate development data before freezing the held evaluation. Never use held reviews for training.
