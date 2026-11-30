# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import logging
import os

import cv2
import numpy as np
import requests

logger = logging.getLogger(__name__)

SAM3_HOST = os.environ.get("SAM3_HOST", "host.docker.internal")
SAM3_PORT = int(os.environ.get("SAM3_PORT", "8002"))
SAM3_URL = f"http://{SAM3_HOST}:{SAM3_PORT}"
REQUEST_TIMEOUT = int(os.environ.get("SAM3_TIMEOUT", "60"))
DEFAULT_THRESHOLD = float(os.environ.get("SAM3_THRESHOLD", "0.35"))

# NMS IoU thresholds
SAME_CLASS_IOU_THRESH = 0.65
CROSS_CLASS_IOU_THRESH = 0.80


def init_context(context):
    context.logger.info(
        "SAM3 Multi-Class Detector init: upstream=%s timeout=%ds threshold=%.2f",
        SAM3_URL,
        REQUEST_TIMEOUT,
        DEFAULT_THRESHOLD,
    )
    try:
        resp = requests.get(f"{SAM3_URL}/health", timeout=5)
        if resp.ok:
            info = resp.json()
            context.logger.info(
                "SAM3 health OK: device=%s model=%s",
                info.get("device"),
                info.get("model"),
            )
        else:
            context.logger.warning(
                "SAM3 health returned HTTP %d", resp.status_code
            )
    except Exception as exc:  # noqa: BLE001
        context.logger.warning(
            "SAM3 service unreachable at startup (%s)", exc
        )


def _bbox_iou(box1: list[float], box2: list[float]) -> float:
    """Calculate IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0.0 else 0.0


def _mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    """Calculate IoU between two 2D binary masks."""
    inter = np.logical_and(m1 > 0, m2 > 0).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(m1 > 0, m2 > 0).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def _to_cvat_mask_and_poly(mask_2d: np.ndarray, box: list[float] | None = None):
    """
    Given a binary 2D mask (H, W) with values 0/1:
    - computes bounding box [xtl, ytl, xbr, ybr]
    - extracts binary crop
    - produces CVAT mask format: flattened_crop + [xtl, ytl, xbr, ybr]
    - produces polygon contour points via cv2
    """
    h, w = mask_2d.shape
    if box is not None and len(box) == 4:
        xtl = int(max(0, min(w - 1, np.floor(box[0]))))
        ytl = int(max(0, min(h - 1, np.floor(box[1]))))
        xbr = int(max(xtl, min(w - 1, np.ceil(box[2]))))
        ybr = int(max(ytl, min(h - 1, np.ceil(box[3]))))
    else:
        ys, xs = np.where(mask_2d > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None, None, None
        xtl = int(xs.min())
        ytl = int(ys.min())
        xbr = int(xs.max())
        ybr = int(ys.max())

    crop = mask_2d[ytl : ybr + 1, xtl : xbr + 1].flatten().tolist()
    cvat_mask = crop + [xtl, ytl, xbr, ybr]
    bbox = [xtl, ytl, xbr, ybr]

    # Polygon contour
    mask_u8 = (mask_2d * 255).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if contours:
        largest = max(contours, key=cv2.contourArea)
        epsilon = 0.005 * cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, epsilon, True)
        if len(approx) >= 3:
            poly_points = approx.reshape(-1, 2).flatten().tolist()
        else:
            poly_points = largest.reshape(-1, 2).flatten().tolist()
    else:
        poly_points = [xtl, ytl, xbr, ytl, xbr, ybr, xtl, ybr]

    return cvat_mask, poly_points, bbox


def handler(context, event):
    context.logger.info("SAM3 Multi-Class Detector handler called")

    try:
        data = event.body
        if isinstance(data, (bytes, bytearray)):
            data = json.loads(data)

        image_b64 = data.get("image")
        if not image_b64:
            return context.Response(
                body=json.dumps({"error": "Missing 'image' field"}),
                headers={},
                content_type="application/json",
                status_code=400,
            )

        threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
        labels = data.get("labels", [])
        prompts = data.get("prompts", {})
        output_shapes = data.get("output_shapes", "both")

        if not labels:
            context.logger.warning("No labels received in payload. Returning empty list.")
            return context.Response(
                body=json.dumps([]),
                headers={},
                content_type="application/json",
                status_code=200,
            )

        context.logger.info(
            "Running multi-class detection for %d classes: %s (threshold=%.2f, output_shapes=%s)",
            len(labels),
            labels,
            threshold,
            output_shapes,
        )

        all_candidates = []

        # Step 1: Run SAM3 text inference for each label
        for label_name in labels:
            text_prompt = prompts.get(label_name) or label_name
            context.logger.info(
                "Evaluating class label=%r with text prompt=%r",
                label_name,
                text_prompt,
            )

            payload = {
                "image": image_b64,
                "text_prompt": text_prompt,
                "threshold": threshold,
            }

            try:
                resp = requests.post(
                    f"{SAM3_URL}/interact",
                    json=payload,
                    timeout=REQUEST_TIMEOUT,
                )
            except requests.exceptions.ConnectionError as exc:
                context.logger.error("SAM3 service unreachable: %s", exc)
                return context.Response(
                    body=json.dumps({"error": f"SAM3 service unreachable: {exc}"}),
                    headers={},
                    content_type="application/json",
                    status_code=503,
                )
            except requests.exceptions.Timeout:
                context.logger.error(
                    "SAM3 timed out after %ds for label=%r",
                    REQUEST_TIMEOUT,
                    label_name,
                )
                continue

            if not resp.ok:
                context.logger.error(
                    "SAM3 error HTTP %d for label=%r: %s",
                    resp.status_code,
                    label_name,
                    resp.text[:300],
                )
                continue

            result = resp.json()
            instances = result.get("instances", [])
            context.logger.info(
                "SAM3 returned %d candidate instances for label=%r",
                len(instances),
                label_name,
            )

            for inst in instances:
                score = float(inst.get("score", 0.0))
                if score < threshold:
                    continue

                raw_mask = inst.get("mask", None)
                box = inst.get("box", None)

                if raw_mask is not None:
                    mask_np = np.array(raw_mask, dtype=np.uint8)
                else:
                    mask_np = None

                all_candidates.append({
                    "label": label_name,
                    "score": score,
                    "box": box,
                    "mask_np": mask_np,
                })

        context.logger.info(
            "Total raw candidates across all %d classes: %d",
            len(labels),
            len(all_candidates),
        )

        # Step 2: Sort candidates by score descending
        all_candidates.sort(key=lambda x: x["score"], reverse=True)

        # Step 3: Non-Maximum Suppression (NMS) to eliminate duplicate detections
        kept_candidates = []
        for cand in all_candidates:
            is_dup = False
            for kept in kept_candidates:
                same_cls = (cand["label"] == kept["label"])
                iou_thresh = SAME_CLASS_IOU_THRESH if same_cls else CROSS_CLASS_IOU_THRESH

                # Fast bounding-box check
                if cand["box"] is not None and kept["box"] is not None:
                    b_iou = _bbox_iou(cand["box"], kept["box"])
                    if b_iou > 0.4:
                        # Compute detailed mask IoU if masks available
                        if cand["mask_np"] is not None and kept["mask_np"] is not None:
                            m_iou = _mask_iou(cand["mask_np"], kept["mask_np"])
                            if m_iou > iou_thresh:
                                is_dup = True
                                break
                        elif b_iou > iou_thresh:
                            is_dup = True
                            break

            if not is_dup:
                kept_candidates.append(cand)

        context.logger.info(
            "After duplicate filtering: kept %d instances (removed %d duplicates)",
            len(kept_candidates),
            len(all_candidates) - len(kept_candidates),
        )

        # Step 4: Format CVAT annotations with both Mask and Bounding Box
        final_annotations = []
        for group_idx, cand in enumerate(kept_candidates, start=1):
            label_name = cand["label"]
            score = cand["score"]
            box = cand["box"]
            mask_np = cand["mask_np"]

            if mask_np is not None:
                cvat_mask, poly_points, calculated_bbox = _to_cvat_mask_and_poly(mask_np, box)
                if cvat_mask is None:
                    continue
            else:
                if box is None:
                    continue
                calculated_bbox = [int(v) for v in box]
                xtl, ytl, xbr, ybr = calculated_bbox
                w = max(1, xbr - xtl + 1)
                h = max(1, ybr - ytl + 1)
                cvat_mask = [1] * (w * h) + [xtl, ytl, xbr, ybr]
                poly_points = [xtl, ytl, xbr, ytl, xbr, ybr, xtl, ybr]

            # 1. Mask annotation (if requested)
            if output_shapes in ("both", "mask"):
                mask_shape = {
                    "label": label_name,
                    "type": "mask",
                    "mask": cvat_mask,
                    "points": poly_points,
                    "confidence": str(score),
                    "group_id": group_idx,
                    "attributes": [
                        {
                            "name": "confidence",
                            "value": f"{score:.4f}",
                        }
                    ],
                }
                final_annotations.append(mask_shape)

            # 2. Bounding Box annotation (if requested)
            if output_shapes in ("both", "rectangle"):
                rect_shape = {
                    "label": label_name,
                    "type": "rectangle",
                    "points": calculated_bbox,
                    "confidence": str(score),
                    "group_id": group_idx,
                    "attributes": [
                        {
                            "name": "confidence",
                            "value": f"{score:.4f}",
                        }
                    ],
                }
                final_annotations.append(rect_shape)

        context.logger.info(
            "SAM3 Multi-Class Detector: returning %d shapes (%d instances) for %d labels",
            len(final_annotations),
            len(kept_candidates),
            len(labels),
        )

        return context.Response(
            body=json.dumps(final_annotations),
            headers={},
            content_type="application/json",
            status_code=200,
        )

    except Exception as exc:  # noqa: BLE001
        context.logger.exception("Unhandled error in SAM3 Multi-Class Detector: %s", exc)
        return context.Response(
            body=json.dumps({"error": f"Internal error: {exc}"}),
            headers={},
            content_type="application/json",
            status_code=500,
        )
