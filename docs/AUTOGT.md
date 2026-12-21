# Candidate labels

The [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) integration uses the Transformers tiny checkpoint. A batch receives one category list per image. Postprocessing scales boxes to original height and width. Keep exact vocabulary matches above threshold and suppress same-class duplicates above 0.5 IoU. Phrase variants may lower recall.

Candidates carry frame and annotation IDs, floating XYXY bounds, track ID, confidence, model snapshot, pipeline version, semantic support and unreviewed status. Semantic support is null for invalid answers. A disagreement is evidence for review, never a reason to manufacture boxes. COCO uses one-based category and image IDs, XYWH and rectangle area. Preserve frames.json for the reference provenance and metrics.json for the semantic model revision.

Use train_review.jsonl to select training IDs. Have a reviewer inspect all objects and supply one complete replacement per line, for example

```json
{"frame_id":"REPLACE","review_status":"verified","reviewer":"REPLACE","objects":[{"category":"car","bbox":[10,20,45,60]}]}
```

Run python scripts/review.py experiments/mini reviews.jsonl reviewed.jsonl. The script validates membership, reviewer, categories and bounds. A human remains responsible for verification. Add reviews: reviewed.jsonl to a new YAML override and repeat preparation and train-vlm in a fresh directory. Reviewed rows replace whole training targets only. Preserve the original held-out cohort.
