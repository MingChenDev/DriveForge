# Architecture

```mermaid
flowchart TD
  Tables --> Projection --> Manifest
  Manifest -->|train references| LoRA
  Manifest -->|RGB| DINO --> Hungarian --> Candidates
  LoRA --> Qwen --> Candidates
  Manifest -->|RGB| ResNet18 --> Cache --> Transformer
  Transformer -->|observed residual| Rank
  Candidates --> Rank --> Review
  Manifest -->|held references| Evaluation
  Rank --> Evaluation --> HTML
```

The CLI resolves YAML overlays and records stage events. datasets.prepare indexes native tables and sorts frames. vlm.encode constructs the supervised prefix. vlm.infer writes one JSON object per frame. evaluation.track maintains independent active sets. world_model.run owns normalization, gradients and best validation checkpoints. curation.rank consumes prediction artifacts only. Evaluation joins on sample_data_token after scoring. The report embeds serialized results and loads images from local file URLs.

The design uses one process per command. Separate commands release GPU allocations between models. JSON indexes favor inspectability at mini scale. Full runs can use substantial system RAM, especially sample_data and ego_pose. For larger corpora partition by scene, stream tables into indexed storage and use transactional artifact manifests.
