"""
=============================================================================
CHAPTER 08: OBJECT DETECTION — FROM SLIDING WINDOWS TO YOLO
=============================================================================
GOAL: Understand the core concepts behind object detection.
      Implement IoU, NMS, anchor boxes from scratch.
      Grasp the YOLO approach.

OBJECT DETECTION answers two questions:
    1. WHERE is the object?  => bounding box (x, y, w, h) — REGRESSION
    2. WHAT is the object?   => class label — CLASSIFICATION

Detection is harder than classification because you must predict BOTH
a variable number of bounding boxes AND their classes.

RUN: python 08_object_detection/exercises.py
=============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

np.random.seed(42)


# ============================================================================
# SECTION 1: SLIDING WINDOW — THE NAIVE APPROACH
# ============================================================================
print("=" * 60)
print("SECTION 1: Sliding Window Detection (Naive)")
print("=" * 60)
# The simplest approach: slide a window across the image at multiple scales,
# classify each window as "object" or "background".
#
# Problem: Computationally infeasible!  At every position, at every scale,
#          you run a full CNN forward pass.  Modern detectors fix this.

# Let's see how many windows we'd need for a 448x448 image:
image_size = 448
scales = [1.0, 0.8, 0.6, 0.4, 0.2]  # fraction of image size
window_sizes = [64, 128, 256, 384]    # different detection sizes
stride = 16  # overlap between windows

total_windows = 0
for scale in scales:
    scaled_size = int(image_size * scale)
    for win_size in window_sizes:
        if win_size > scaled_size:
            continue
        # Number of positions = floor((scaled_size - win_size) / stride) + 1
        positions = (scaled_size - win_size) // stride + 1
        total_windows += positions ** 2

print(f"For a {image_size}x{image_size} image:")
print(f"  Total sliding windows: {total_windows:,}")
print(f"  At one CNN pass per window (say ResNet-50 ~ 4B FLOPs):")
print(f"  Total FLOPs: {total_windows * 4e9 / 1e12:.1f} TFLOPs — IMPOSSIBLE!")
print()
print("This is why modern detectors DON'T use sliding windows.")


# ============================================================================
# SECTION 2: IoU — INTERSECTION OVER UNION
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 2: IoU — The Bounding Box Metric")
print("=" * 60)
# IoU measures how much two boxes overlap.
# IoU = area(A ∩ B) / area(A ∪ B)
# It's the standard metric for detection accuracy AND used in NMS.

def compute_iou(box1, box2):
    """
    Compute Intersection over Union between two boxes.

    Args:
        box1, box2: tuple/list of (x1, y1, x2, y2) — top-left and bottom-right.
                    x increases RIGHT, y increases DOWN.

    Returns:
        IoU value in [0, 1]
    """
    # ---> FILL: Implement IoU calculation ---
    # YOUR CODE HERE:

    # Intersection coordinates (top-left of intersection)
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    # Intersection coordinates (bottom-right of intersection)
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])

    # Intersection area (could be zero if boxes don't overlap)
    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    # Area of each box
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Union area
    union_area = area1 + area2 - inter_area

    if union_area == 0:
        return 0.0

    return inter_area / union_area


# Test IoU
test_boxes = [
    ("Perfect overlap", [0, 0, 10, 10], [0, 0, 10, 10], 1.0),
    ("No overlap",      [0, 0, 10, 10], [20, 20, 30, 30], 0.0),
    ("50% overlap",     [0, 0, 10, 10], [5, 0, 15, 10], 0.333),
    ("One inside other", [0, 0, 10, 10], [2, 2, 5, 8], 0.18),  # area 18 in area 100 => 0.18
]

print("IoU Test Cases:")
for name, b1, b2, expected in test_boxes:
    iou = compute_iou(b1, b2)
    status = "✓" if abs(iou - expected) < 0.05 else "✗"
    print(f"  {status} {name}: IoU = {iou:.4f} (expected ~{expected})")


# ### THINK 01: Why IoU and not just distance? ###
# Two boxes can be close in center but have vastly different sizes.
# IoU captures BOTH position AND size similarity.
# What does IoU = 0.5 look like? Try to visualize it.


# Visualize some box pairs
def plot_boxes(boxes_pairs, filename):
    fig, axes = plt.subplots(1, len(boxes_pairs), figsize=(4 * len(boxes_pairs), 4))
    if len(boxes_pairs) == 1:
        axes = [axes]

    for ax, (name, b1, b2) in zip(axes, [("Perfect overlap", [0, 0, 10, 10], [0, 0, 10, 10]),
                                          ("No overlap",      [0, 0, 10, 10], [20, 20, 30, 30]),
                                          ("Partial overlap",  [0, 0, 10, 10], [5, 0, 15, 10])]):
        ax.set_xlim(-5, 35); ax.set_ylim(-5, 35)
        ax.add_patch(patches.Rectangle((b1[0], b1[1]), b1[2]-b1[0], b1[3]-b1[1],
                                        fill=True, alpha=0.3, color="blue", label="Box A"))
        ax.add_patch(patches.Rectangle((b2[0], b2[1]), b2[2]-b2[0], b2[3]-b2[1],
                                        fill=True, alpha=0.3, color="red", label="Box B"))
        iou = compute_iou(b1, b2)
        ax.set_title(f"{name}\nIoU = {iou:.3f}")
        ax.legend(); ax.set_aspect("equal")

    plt.tight_layout()
    plt.savefig(filename, dpi=100)
    print(f"[Saved] {filename}")
    plt.close()


plot_boxes(None, "08_object_detection/iou_examples.png")


# ============================================================================
# SECTION 3: NMS — NON-MAXIMUM SUPPRESSION
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 3: Non-Maximum Suppression (NMS)")
print("=" * 60)
# Object detectors typically produce MANY overlapping boxes for the same
# object.  NMS removes redundant boxes, keeping only the "best" one.
#
# Algorithm:
#   1. Sort all boxes by confidence score (descending)
#   2. Pick the highest-confidence box and add it to the "kept" list
#   3. Remove all remaining boxes that have IoU > threshold with the picked box
#   4. Repeat until no boxes remain

def non_max_suppression(boxes, scores, iou_threshold=0.5):
    """
    Perform NMS on a set of bounding boxes.

    Args:
        boxes: numpy array of shape (N, 4)  [x1, y1, x2, y2]
        scores: numpy array of shape (N,)   confidence scores
        iou_threshold: boxes with IoU > this are suppressed

    Returns:
        keep_indices: indices of boxes to keep
    """
    if len(boxes) == 0:
        return []

    # Convert to corner format: [x1, y1, x2, y2]
    # ---> FILL: Sort boxes by score and implement NMS ---
    # YOUR CODE HERE:

    # Sort by score (descending)
    order = scores.argsort()[::-1]

    keep = []
    while len(order) > 0:
        # Pick the box with the highest score
        current = order[0]
        keep.append(current)

        if len(order) == 1:
            break

        # Compute IoU of the current box with all remaining boxes
        ious = np.array([compute_iou(boxes[current], boxes[i]) for i in order[1:]])

        # Keep only boxes with IoU <= threshold
        mask = ious <= iou_threshold
        order = order[1:][mask]

    return keep


# Generate synthetic boxes for NMS demonstration
# Simulate: 1 real object with 5 overlapping detection boxes
detections = np.array([
    [10, 10, 50, 50],   # Box A (good detection)
    [12, 12, 48, 48],   # Box B (very close to A — should be suppressed)
    [8, 8, 52, 52],     # Box C (slightly off — should be suppressed)
    [60, 60, 90, 90],   # Box D (different object — should be kept)
    [62, 58, 92, 88],   # Box E (close to D — should be suppressed)
], dtype=np.float32)

scores = np.array([0.9, 0.85, 0.7, 0.95, 0.8])

keep_indices = non_max_suppression(detections, scores, iou_threshold=0.5)
print(f"\nNMS Result: kept boxes at indices {keep_indices}")
print(f"Kept scores: {scores[keep_indices]}")
print("Expected: indices 3 (score 0.95) and 0 (score 0.9) should be kept")

# Visualize NMS
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
colors = ["red", "blue", "green", "orange", "purple"]
# Before NMS
for i in range(len(detections)):
    ax1.add_patch(patches.Rectangle(
        (detections[i, 0], detections[i, 1]),
        detections[i, 2] - detections[i, 0], detections[i, 3] - detections[i, 1],
        fill=False, edgecolor=colors[i], linewidth=2, label=f"Box {i} ({scores[i]:.2f})"))
ax1.set_xlim(0, 100); ax1.set_ylim(0, 100)
ax1.set_title("Before NMS (5 boxes)"); ax1.legend(fontsize=7)

# After NMS
for idx_idx, i in enumerate(keep_indices):
    ax2.add_patch(patches.Rectangle(
        (detections[i, 0], detections[i, 1]),
        detections[i, 2] - detections[i, 0], detections[i, 3] - detections[i, 1],
        fill=False, edgecolor=colors[idx_idx], linewidth=2, label=f"Box {i} ({scores[i]:.2f})"))
ax2.set_xlim(0, 100); ax2.set_ylim(0, 100)
ax2.set_title("After NMS (kept boxes)"); ax2.legend(fontsize=7)

plt.tight_layout()
plt.savefig("08_object_detection/nms_demo.png", dpi=100)
print("[Saved] nms_demo.png")
plt.close()


# ### THINK 02: NMS edge cases ###
# What happens when two DIFFERENT objects are very close?
# What IoU threshold is best? Too low => removes correct boxes.
#                               Too high => keeps duplicates.


# ============================================================================
# SECTION 4: ANCHOR BOXES (PRIOR BOXES)
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Anchor Boxes")
print("=" * 60)
# Anchor boxes are PRE-DEFINED boxes of various sizes and aspect ratios
# placed at every spatial location of a feature map.
#
# The network predicts OFFSETS to refine these anchors (= regression)
# instead of predicting boxes from scratch.
#
# This is the key idea behind Faster R-CNN, SSD, RetinaNet, and YOLO.

def generate_anchors(feature_map_size, image_size, scales, aspect_ratios):
    """
    Generate anchor boxes at each grid cell of a feature map.

    Args:
        feature_map_size: int (e.g., 7 means 7x7 grid)
        image_size: int (image is image_size x image_size)
        scales: list of anchor scales relative to grid cell size
        aspect_ratios: list of (width_ratio, height_ratio) pairs

    Returns:
        anchors: numpy array of shape (num_anchors, 4) in [x1, y1, x2, y2] format
    """
    stride = image_size / feature_map_size
    anchors = []

    # ---> FILL: Generate anchor boxes ---
    # YOUR CODE HERE:

    for y in range(feature_map_size):
        for x in range(feature_map_size):
            # Center of this grid cell in image coordinates
            cx = (x + 0.5) * stride
            cy = (y + 0.5) * stride

            for scale in scales:
                for (ar_w, ar_h) in aspect_ratios:
                    # Base size of the anchor
                    bw = stride * scale * ar_w
                    bh = stride * scale * ar_h

                    # Convert center + size to corner format
                    x1 = cx - bw / 2
                    y1 = cy - bh / 2
                    x2 = cx + bw / 2
                    y2 = cy + bh / 2
                    anchors.append([x1, y1, x2, y2])

    return np.array(anchors)


# Demonstrate anchors
anchors = generate_anchors(
    feature_map_size=7,
    image_size=224,
    scales=[0.5, 1.0, 2.0],
    aspect_ratios=[(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)],
)
print(f"\nTotal anchors generated: {len(anchors)}")
print(f"  Grid: 7x7 = 49 positions")
print(f"  Per position: 3 scales x 3 ratios = 9 anchors")
print(f"  Total: 49 x 9 = {49 * 9}")  # 441

# Visualize anchors at a few grid positions
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
# Show anchors at center grid cell (3,3)
for ax, (cx_pos, cy_pos) in zip(axes, [(2, 2), (4, 4)]):
    ax.set_xlim(0, 224); ax.set_ylim(0, 224)
    ax.set_aspect("equal")

    # Draw grid
    stride = 224 / 7
    for i in range(8):
        ax.axvline(i * stride, color="gray", alpha=0.3)
        ax.axhline(i * stride, color="gray", alpha=0.3)

    # Compute which anchors belong to this grid cell
    cell_center_x = (cx_pos + 0.5) * stride
    cell_center_y = (cy_pos + 0.5) * stride
    for anchor in anchors:
        center_x = (anchor[0] + anchor[2]) / 2
        center_y = (anchor[1] + anchor[3]) / 2
        if abs(center_x - cell_center_x) < stride / 2 and abs(center_y - cell_center_y) < stride / 2:
            ax.add_patch(patches.Rectangle(
                (anchor[0], anchor[1]), anchor[2] - anchor[0], anchor[3] - anchor[1],
                fill=False, edgecolor="blue", alpha=0.5, linewidth=1))

    ax.scatter(cell_center_x, cell_center_y, color="red", s=30, zorder=5)
    ax.set_title(f"Anchors at grid ({cx_pos},{cy_pos})")

plt.tight_layout()
plt.savefig("08_object_detection/anchor_boxes.png", dpi=100)
print("[Saved] anchor_boxes.png")
plt.close()


# ============================================================================
# SECTION 5: BOUNDING BOX ENCODING/DECODING
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Box Encoding/Decoding")
print("=" * 60)
# The network doesn't predict (x1, y1, x2, y2) directly.
# Instead, it predicts OFFSETS relative to anchor boxes:
#
# Given: anchor box (xa, ya, wa, ha) — center_x, center_y, width, height
#        ground truth (xg, yg, wg, hg)
#
# Encoding (target for the network to predict):
#   tx = (xg - xa) / wa       # offset in x, normalized by anchor width
#   ty = (yg - ya) / ha       # offset in y, normalized by anchor height
#   tw = log(wg / wa)         # log-scale for width
#   th = log(hg / ha)         # log-scale for height
#
# Decoding (convert network output back to boxes):
#   x_pred = tx * wa + xa
#   y_pred = ty * ha + ya
#   w_pred = exp(tw) * wa
#   h_pred = exp(th) * ha

def encode_boxes(anchors, gt_boxes):
    """
    Encode ground-truth boxes relative to anchor boxes.

    Args:
        anchors: (N, 4)  each as [x1, y1, x2, y2]
        gt_boxes: (N, 4) each as [x1, y1, x2, y2]

    Returns:
        encoded: (N, 4) as [tx, ty, tw, th]
    """
    # Convert to center-size format
    anchor_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
    anchor_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
    anchor_w = anchors[:, 2] - anchors[:, 0]
    anchor_h = anchors[:, 3] - anchors[:, 1]

    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2.0
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2.0
    gt_w = gt_boxes[:, 2] - gt_boxes[:, 0]
    gt_h = gt_boxes[:, 3] - gt_boxes[:, 1]

    # ---> FILL: Compute the encoded targets ---
    # YOUR CODE HERE:
    tx = (gt_cx - anchor_cx) / anchor_w
    ty = (gt_cy - anchor_cy) / anchor_h
    tw = np.log(gt_w / anchor_w)
    th = np.log(gt_h / anchor_h)

    return np.stack([tx, ty, tw, th], axis=1)


# Test encoding/decoding
anchor = np.array([[50, 50, 150, 150]])  # 100x100 box at (100, 100)
gt = np.array([[80, 80, 160, 160]])      # offset and smaller box
encoded = encode_boxes(anchor, gt)
print(f"\nAnchor: {anchor[0]}")
print(f"GT:     {gt[0]}")
print(f"Encoded (tx, ty, tw, th): {encoded[0]}")


# ============================================================================
# SECTION 6: YOLO CONCEPTUAL OVERVIEW
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 6: YOLO — You Only Look Once")
print("=" * 60)
# YOLO's key insight: Treat detection as a SINGLE regression problem.
# One forward pass of the network predicts ALL boxes and ALL classes.
#
# YOLO divides the image into an S x S grid.
# Each grid cell predicts:
#   - B bounding boxes (x, y, w, h, confidence)
#   - C class probabilities
#
# The output tensor shape: S x S x (5*B + C)
#
# YOLO v1 (2015): 7x7 grid, 2 boxes per cell, 20 classes (PASCAL VOC)
# YOLO v8 (2023): anchor-free, decoupled head, much more advanced
#
# Key advantages of YOLO:
#   1. Extremely fast (real-time: 45+ FPS)
#   2. Sees the entire image at once (context-aware)
#   3. End-to-end trainable


# ### EXERCISE 01: YOLO-style grid assignment ###
# Given a ground truth box, which grid cell is it assigned to?
# ---> FILL: Implement grid cell assignment
# YOUR CODE HERE:

def assign_to_grid(boxes, grid_size=7, image_size=448):
    """
    Assign each ground truth box to the nearest grid cell.

    Args:
        boxes: (N, 4)  ground truth boxes in [x1, y1, x2, y2]
        grid_size: S (e.g., 7 for a 7x7 grid)
        image_size: pixel size of the image

    Returns:
        grid_indices: (N, 2)  (grid_y, grid_x) for each box
    """
    cell_size = image_size / grid_size
    centers_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    centers_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    grid_x = (centers_x // cell_size).astype(int)
    grid_y = (centers_y // cell_size).astype(int)

    # Clamp to valid range
    grid_x = np.clip(grid_x, 0, grid_size - 1)
    grid_y = np.clip(grid_y, 0, grid_size - 1)

    return np.stack([grid_y, grid_x], axis=1)


# Test grid assignment
test_boxes_gt = np.array([
    [50, 50, 150, 150],
    [300, 100, 400, 200],
    [10, 380, 100, 440],
])
grid_cells = assign_to_grid(test_boxes_gt, grid_size=7, image_size=448)
for i, (box, (gy, gx)) in enumerate(zip(test_boxes_gt, grid_cells)):
    center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
    print(f"  Box {i}: center={center} -> grid cell ({gy}, {gx})")


# ============================================================================
# SECTION 7: MEAN AVERAGE PRECISION (mAP) CONCEPT
# ============================================================================
print("\n" + "=" * 60)
print("SECTION 7: mAP — The Detection Metric")
print("=" * 60)
# mAP is the standard metric for object detection.
#
# 1. For each class, compute Precision-Recall curve
# 2. AP = area under the Precision-Recall curve (interpolated)
# 3. mAP = mean of AP across all classes
#
# A detection is "correct" if:
#   - Predicted class == ground truth class
#   - IoU(predicted box, ground truth box) >= threshold (usually 0.5)
#
# Precision = TP / (TP + FP)     — of all things we predicted, how many are correct?
# Recall    = TP / (TP + FN)     — of all ground truth objects, how many did we find?

# Simplified AP calculation for understanding
def compute_ap(recalls, precisions):
    """
    Compute Average Precision from recall/precision pairs.
    Uses 11-point interpolation (VOC 2007 style).
    """
    # ---> FILL: Implement 11-point interpolated AP ---
    # YOUR CODE HERE:
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        # Find max precision at recall >= t
        p_at_t = max([p for r, p in zip(recalls, precisions) if r >= t] + [0])
        ap += p_at_t

    return ap / 11.0


# Simulated data (sorted by confidence, descending)
all_boxes = list(range(20))  # 20 detections
is_tp = [1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0]
num_gt = 7  # 7 actual ground truth objects

# Compute precision/recall at each threshold
tp_cumsum = np.cumsum(is_tp)
fp_cumsum = np.arange(1, len(is_tp) + 1) - tp_cumsum

precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
recalls = tp_cumsum / num_gt

ap = compute_ap(recalls, precisions)
print(f"\nSimulated AP: {ap:.4f}")

# Visualize PR curve
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recalls, precisions, marker="o", drawstyle="steps-post")
ax.fill_between(recalls, precisions, alpha=0.2, step="post")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_title(f"Precision-Recall Curve (AP = {ap:.3f})")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("08_object_detection/pr_curve.png", dpi=100)
print("[Saved] pr_curve.png")
plt.close()


# ============================================================================
# CONCEPT CHECKPOINT
# ============================================================================
# 1. Why do anchor boxes help? What problem do they solve compared to
#    predicting (x,y,w,h) directly?
# 2. Why use log-space for width/height encoding? (tw = log(w/wa))
# 3. What happens if you set the NMS IoU threshold to 1.0? To 0.0?
# 4. In YOLO, what does the "confidence" score represent?
#    (Hint: Pr(Object) * IoU(pred, truth))
# 5. Why is mAP@0.5 different from mAP@0.5:0.95 (COCO metric)?

print("\n" + "=" * 60)
print("CHAPTER 08 COMPLETE — You understand object detection core concepts.")
print("=" * 60)
