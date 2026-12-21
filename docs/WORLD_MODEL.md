# Forecasting future features

ResNet18 ImageNet weights are loaded locally, classifier removed, batch normalization frozen in evaluation mode. Store the first dim pooled channels, up to 512. A prefix is inexpensive but can discard useful features. Normalize each channel using only training-frame mean and population standard deviation with a 1e−4 floor.

For a start index i, X = z[i:i+8] and Y = z[i+8:i+12]. Reject mixed scenes, cameras or gaps outside 0.35–0.65 seconds times stride. Adjacent windows overlap within a split. At stride one targets span 0.5 to 2 seconds after the last input.

Persistence repeats the last vector. Linear regression flattens history and learns a residual per horizon. The Transformer adds learned positions to projected history, applies two four-head encoder blocks, and maps the final token to H × D residuals. Add the last observation to both learned predictions. Bidirectional attention is restricted to observed history. No teacher forcing is needed.

Minimize Σ(ŷ−y)²/(BHD). AdamW, gradient clipping and validation patience govern optimization. Save best and latest parameters separately inside the same checkpoint. Reconstruct normalization from unchanged latents and manifest on resume. Prediction residuals become available only after observation. This is a passive forecast with no action conditioning or pixel synthesis.

Synthetic cpu02 Transformer horizon MSE was 0.01351, 0.02480, 0.03307 and 0.05256. Linear won every horizon. Sinusoids have a simple linear recurrence, so this result provides little evidence about performance on road imagery.
