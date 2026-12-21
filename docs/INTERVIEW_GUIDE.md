# Engineering walkthrough

**What does a vision-language model learn?** A visual encoder converts image patches into representations the language decoder can condition on. The decoder predicts tokens. Here the desired tokens describe presence and counts. A count response alone cannot localize a pedestrian.

**What changes during tuning?** For a frozen attention weight W, LoRA computes Wx + (α/r)BAx. Only low-rank factors A and B in language query and value projections receive updates. QLoRA stores the frozen base in four-bit form and computes with higher precision. Inspect vlm.encode to see why image tokens and user instructions have ignored labels. The detector and ResNet stay fixed. The linear predictor and temporal Transformer train their own weights.

**What is the world model?** A predictor of future observations in feature space. Predicting embeddings costs less than predicting pixels and avoids scoring every texture variation. It also hides detail, especially small actors. Trace windows through Forecast.forward. Eight historical tokens exchange information through attention. The final representation produces four vectors in parallel. Future embeddings appear only in loss and retrospective scoring.

**Why split first?** Random frame splitting would put near duplicates in both sets. Scene grouping includes all cameras. Training-only normalization prevents distribution leakage. The held cohort stays outside early stopping and review import.

**How are identities linked?** Hungarian assignment solves a global bipartite matching problem between active tracks and new detections. A greedy decision can consume the only feasible partner for another track. Identity switches reveal failures that detection AP alone misses.

**What makes a label trustworthy?** Detector boxes are pseudo-labels. Semantic agreement raises confidence but cannot establish truth. A human can verify or replace the full annotation. Projected 3D references remain imperfect image proxies. A large forecast error can reflect novelty, ego motion or lighting. Evaluate ranking by errors found per review budget against expected random sampling.

**What evidence is available?** The synthetic benchmark tested backpropagation and checkpoint reuse. Linear MSE 0.01283 beat Transformer 0.03099 and persistence 0.51834. Always distinguish this controlled result from held-out driving metrics. Explain precision, identity matching and horizon errors using EVALUATION.md. Real VLM gains remain unknown.

**How would you extend it?** Synchronize cameras using timestamps, transform features into a shared ego frame and fuse depth-aware features in bird’s-eye view. LiDAR can supervise depth and visibility. Condition forecasts on ego actions, evaluate uncertainty, and compare larger encoders under identical splits and compute budgets. Add out-of-fold residuals for training review and independent human audits before claiming quality improvements.
