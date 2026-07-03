# Chapter 08 — Object Detection: From Sliding Windows to YOLO

Understand the core concepts behind object detection. Implement IoU, NMS, and
anchor boxes from scratch.

## Sections

### 1. Sliding Window (Naive)
- Counts the windows needed for a 448×448 image across scales/sizes/strides —
  demonstrates it's computationally infeasible (TFLOPs). This motivates modern
  detectors.

### 2. IoU — Intersection over Union
- `compute_iou(box1, box2)` in `[x1,y1,x2,y2]` format. FILL: intersection
  coords, inter area, union area. Tested on 4 cases (perfect/no/partial/insided).
  Plots box pairs (`iou_examples.png`). THINK: why IoU and not just distance?

### 3. Non-Maximum Suppression (NMS)
- Sort by score, keep the top, suppress IoU-overlapping boxes, repeat. FILL:
  the sort-then-keep loop. Demonstrated on 5 overlapping detections.
  (`nms_demo.png`). THINK: NMS edge cases (close objects, threshold choice).

### 4. Anchor Boxes
- Pre-defined boxes at each feature-map grid cell; the net predicts offsets to
  them. `generate_anchors` places scaled/aspect-ratioed boxes at each cell. FILL:
  the nested loop over grid, scales, aspect ratios. Plots anchors per cell
  (`anchor_boxes.png`).

### 5. Box Encoding/Decoding
- Network predicts `tx,ty,tw,th` offsets relative to anchors (center delta
  normalized by anchor size, log-scale for w/h). FILL: the encode formulas.

### 6. YOLO Conceptual Overview
- Detection as a single regression; S×S grid; output tensor `S×S×(5B+C)`. FILL:
  `assign_to_grid` maps a GT box center to its grid cell.

### 7. mAP — The Detection Metric
- Precision-Recall per class, AP as area under the curve. FILL: 11-point
  interpolated `compute_ap`. Plots a PR curve (`pr_curve.png`).

## Key takeaways
- Detection = WHERE (regression) + WHAT (classification).
- IoU captures both position and size similarity — the standard detection metric
  and the basis of NMS.
- Anchor boxes let the net predict small offsets instead of boxes from scratch.
- Log-space width/height encoding keeps the regression target well-scaled.
- mAP@0.5 vs mAP@0.5:0.95 (COCO) averages over IoU thresholds.

## Outputs
- `iou_examples.png`, `nms_demo.png`, `anchor_boxes.png`, `pr_curve.png`