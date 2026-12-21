# Failure recovery

- DNS failure during pip or bootstrap requires a connected shell or an offline wheelhouse and copied model directories. The CLI never fetches weights automatically. For interrupted snapshot downloads preserve partial folders and complete them with huggingface_hub.snapshot_download at the intended revision. Include revision.txt.
- If doctor fails, compare nvidia-smi with torch.version.cuda and reinstall matching torch and torchvision wheels. The driver CUDA ceiling differs from the linked runtime. CPU smoke requires no CUDA toolkit.
- For memory pressure use infer_batch 1, reduce pixels in a new run and check sequence lengths. Accumulation changes the effective batch but cannot shrink a single image. Full trainval metadata can require substantial host memory.
- Missing images or tokens indicate an incomplete release or incorrect root. No complete windows means too few contiguous observations in a split. The step preset cannot support forecasting.
- If local HTML images are blank, open report.html directly on the machine hosting the recorded paths. Browser file restrictions can block local images. The report contains local data. Do not publish it without review.
- The dashboard renders available artifacts. Run evaluate-vlm, track and autogt again after changing from baseline to tuned semantic answers. Use a fresh directory for a new experiment.
