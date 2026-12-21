# Experiment protocol

Run from one checkout with one writer per directory. Set an explicit --run and --config for every stage. mini.yaml supplies defaults. A resolved config mismatch fails. metrics.json records Git HEAD if available, package inventory, device, sample counts, model snapshots, events, warnings, exceptions and peak allocated CUDA bytes. training_history.csv logs epoch duration. Retain the entire directory together with immutable data and model snapshots. Protect file paths and licenses before sharing.

The download helper resolves upstream HEAD on first use. Reuse the same folders and revision.txt for replication. It does not pin a universal upstream commit. Record python -m pip freeze locally after installation. Direct dependencies are pinned but transitive dependencies are not locked. No file-content hash verification of local datasets. Changed inputs, code, reviews or adapters require a fresh run even if the YAML is unchanged.

Reissue the same command after interruption. Frame predictions resume at completed JSONL lines, latent extraction restarts until an atomic tensor save, model training resumes at completed epochs. Repeated tracking and reporting rebuild derived files. No mid-epoch resume. Seeds control assignment, initialization and epoch shuffling. CUDA kernels may still vary.

Local validation used system PyTorch and existing pytest 9.2.0 loaded from a neighboring environment. The declared test extra pins 8.4.2 for fresh installs. Wheel installation with --no-deps --no-build-isolation succeeded. Editable installation failed. Run tests again after installing the optional stack.
