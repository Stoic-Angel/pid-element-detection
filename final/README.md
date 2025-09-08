### Results
- Final epoch (from `final/results (1).csv`):
  - mAP50: 0.13909
  - mAP50-95: 0.06449
  - Precision: 0.20654
  - Recall: 0.22364
- Best observed during training:
  - mAP50 (best): 0.209
  - mAP50-95 (best): 0.079
  - Precision (best): 0.239
  - Recall (best): 0.226
- See `training_metrics.jpg` for mAP and loss over epoch

### Reasoning (models, hyperparams, evaluation)
- Model choice: I began with Faster R-CNN R50-FPN (Detectron2) for a classic, well‑understood baseline. I then pivoted to a YOLO workflow for training/eval because it accelerated iteration on my hardware (Darwin, no CUDA). YOLO’s lighter runtime, built‑in logging to CSV, and simpler dependency stack reduced friction (MPS quirks with Detectron2 were slowing convergence/throughput). Keeping both let me compare families while unblocking progress.
- Data format: raw `.npy` → a unified JSON with stable class IDs. Makes the same annotations usable by both stacks (Detectron2 and YOLO adapters).
- Hyperparameters: batch=2 was constrained by memory and keeps the step time short. lr=2.5e‑3 is a safe starting point for small‑batch detection and matched YOLO defaults reasonably well; with a fixed split and no LR schedule, it isolates the effect of data/architecture. ~1.5k iters was chosen to get a quick learning curve and detect under/overfit trends without long burns. Eval thresholds used conf=0.25 and IoU=0.5 to report PR/F1/IoU alongside mAP50/95 from the CSV.
- Evaluation: mAP50/95 read from the results CSV (standard in YOLO training logs).
- Takeaways: the model picks up signal early and plateaus around the reported mAP50. Precision/recall were modest. :(

### How to improve
- Longer training and proper LR schedule (warmup + multi-step or cosine).
- Stronger augmentations (mosaic/mixup, color/affine) and class balancing (reweighting or focal tuning).
- Backbone upgrades (ResNet-101, Swin, or YOLOv8n/s/m depending on latency target).
- Label and bbox quality pass; normalize annotation policy for words/symbols.
- Multi-scale training and higher input resolution if memory allows.
