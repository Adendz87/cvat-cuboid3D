# Copyright (C) CVAT.ai Corporation
#
# SPDX-License-Identifier: MIT
#
# SAM3 Nuclio Interactor Function for CVAT
#
# Receives CVAT Interactor events, forwards image+bbox to the SAM3 FastAPI
# service running natively on the host Mac (host.docker.internal:8001),
# and returns a CVAT-compatible mask response.
#
# CVAT sends:
#   event.body = {
#       "image":      "<base64 string>",
#       "pos_points": [[x, y], ...],
#       "neg_points": [[x, y], ...],
#       "obj_bbox":   [[x1, y1], [x2, y2]],   # or None
#   }
#
# SAM3 service expects:
#   POST /interact
#   {
#       "image":    "<base64 string>",
#       "obj_bbox": [x1, y1, x2, y2],   # flat list
#       "threshold": 0.4,
#   }
#
# SAM3 service returns:
#   { "mask": [[0|1, ...], ...], "score": float }   # 2-D binary mask
#
# CVAT Interactor response contract (lambda-manager.ts):
#   Option A (new): { "shapes": [{ "points": <rle_list>, "type": "mask", ... }] }
#   Option B (legacy): { "mask": [[0|1, ...], ...] }  → auto-converted to RLE
#
# We return Option B for simplicity; CVAT's lambda-manager auto-converts it.

from __future__ import annotations

import json
import logging
import os

import requests

logger = logging.getLogger(__name__)

# SAM3 service URL — host.docker.internal resolves to Mac host from Docker
SAM3_HOST = os.environ.get("SAM3_HOST", "host.docker.internal")
SAM3_PORT = int(os.environ.get("SAM3_PORT", "8002"))
SAM3_URL = f"http://{SAM3_HOST}:{SAM3_PORT}"
REQUEST_TIMEOUT = int(os.environ.get("SAM3_TIMEOUT", "25"))


def init_context(context):
    context.logger.info(
        "SAM3 Interactor init: upstream=%s timeout=%ds", SAM3_URL, REQUEST_TIMEOUT
    )
    # Verify connectivity to SAM3 service (non-fatal at startup)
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
                "SAM3 health returned HTTP %d — will retry on first request", resp.status_code
            )
    except Exception as exc:  # noqa: BLE001
        context.logger.warning(
            "SAM3 service unreachable at startup (%s) — will retry on first request", exc
        )


def _parse_bbox(obj_bbox):
    """Normalize CVAT obj_bbox to flat [x1, y1, x2, y2]."""
    if obj_bbox is None:
        return None
    # CVAT sends obj_bbox as [[x1, y1], [x2, y2]] (two-point list)
    if (
        isinstance(obj_bbox, (list, tuple))
        and len(obj_bbox) == 2
        and isinstance(obj_bbox[0], (list, tuple))
    ):
        x1, y1 = obj_bbox[0]
        x2, y2 = obj_bbox[1]
        return [x1, y1, x2, y2]
    # Already flat [x1, y1, x2, y2]
    if isinstance(obj_bbox, (list, tuple)) and len(obj_bbox) == 4:
        return [float(v) for v in obj_bbox]
    return None


def handler(context, event):
    context.logger.info("SAM3 handler called")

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

        raw_bbox = data.get("obj_bbox")
        bbox = _parse_bbox(raw_bbox)
        threshold = float(data.get("threshold", 0.4))

        context.logger.info("bbox=%s threshold=%.2f", bbox, threshold)

        if bbox is None:
            # No bounding box provided — SAM3 uses full-image box
            # We rely on the CVAT UI always sending obj_bbox for interactors
            # configured with startswith_box_optional=true.
            context.logger.warning(
                "No obj_bbox provided; SAM3 bounding-box prompting requires a box. "
                "The result will cover the whole image."
            )

        # Build request to SAM3 service
        payload = {
            "image": image_b64,
            "obj_bbox": bbox,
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
            context.logger.error("SAM3 service timed out after %ds", REQUEST_TIMEOUT)
            return context.Response(
                body=json.dumps({"error": "SAM3 inference timed out"}),
                headers={},
                content_type="application/json",
                status_code=504,
            )

        if not resp.ok:
            context.logger.error(
                "SAM3 service error HTTP %d: %s", resp.status_code, resp.text[:500]
            )
            return context.Response(
                body=json.dumps({"error": f"SAM3 error {resp.status_code}: {resp.text[:200]}"}),
                headers={},
                content_type="application/json",
                status_code=resp.status_code,
            )

        result = resp.json()
        mask = result.get("mask")
        score = result.get("score", 0.0)

        context.logger.info(
            "SAM3 response OK: score=%.4f mask_rows=%d",
            score,
            len(mask) if mask else 0,
        )

        # Return mask in CVAT legacy format — lambda-manager auto-converts to RLE
        return context.Response(
            body=json.dumps({"mask": mask}),
            headers={},
            content_type="application/json",
            status_code=200,
        )

    except Exception as exc:  # noqa: BLE001
        context.logger.exception("Unhandled error in SAM3 handler: %s", exc)
        return context.Response(
            body=json.dumps({"error": f"Internal error: {exc}"}),
            headers={},
            content_type="application/json",
            status_code=500,
        )
