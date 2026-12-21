# Metric definitions

Presence precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN). Empty denominators yield zero. Macro averages all configured categories. Micro pools counts. Invalid responses have no predicted positives, zero exact-match credit and count penalty max(1, reference count) per category. Thus count_mae is penalized MAE. Check validity separately when reference frames are empty.

Detection evaluates local projected 2D boxes. Globally order predictions by confidence per class and greedily match the highest-IoU unused reference in the same frame. Integrate the all-points precision envelope over recall. AP50 uses 0.50. mAP averages ten thresholds 0.50 through 0.95 and classes with references. The detector threshold limits achievable recall. This is neither COCO's full evaluator nor the official nuScenes 3D score.

For tracking, maximize eligible co-occurrences over a global one-to-one identity assignment per scene-camera. IDF1 = 2 IDTP/(reference detections + predicted detections). Count switches against the previous matched ID and fragmentation upon recovery from a missed labeled observation. No HOTA implementation. Forecast relative gain = 1 − model MSE / persistence MSE. Negative values mean worse. Treat overlapping windows as dependent observations.

The report shows recorded curves, first-coordinate projections, track overlays and review rankings. Values for absent stages are omitted. Synthetic comparisons are limited to forecasting. See README for recorded results.
