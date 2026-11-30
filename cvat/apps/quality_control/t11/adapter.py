"""Adapter converting between CVAT Task data and T11 schema."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

from cvat.apps.dataset_manager.task import get_task_data
from cvat.apps.engine.media_io.frame_provider import make_frame_provider
from cvat.apps.engine.models import Task

logger = logging.getLogger("cvat.quality_control.t11")


class TaskDataAdapter:
    """Extracts CVAT Task data and converts coordinates and schemas for T11."""

    @staticmethod
    def extract_task_payload(task_id: int) -> Dict[str, Any]:
        """Extract all images and annotations from a CVAT Task."""
        db_task = Task.objects.select_related("data").get(pk=task_id)
        if not db_task.data:
            raise ValueError(f"Task {task_id} has no data attached")

        # 1. Labels mapping {label_id: label_name}
        labels_map = {lbl.id: lbl.name for lbl in db_task.get_labels()}

        # 2. Frames & Images
        frame_provider = make_frame_provider(db_task)
        total_frames = db_task.data.size

        # Image name mapping
        image_records = {img.frame: img.path for img in db_task.data.images.all()}

        frame_to_image_id: Dict[int, str] = {}
        image_id_to_frame: Dict[str, int] = {}
        images_payload: List[Dict[str, Any]] = []

        for frame_idx in range(total_frames):
            orig_path = image_records.get(frame_idx, f"frame_{frame_idx}")
            stem = Path(orig_path).stem
            img_id = stem if stem else f"frame_{frame_idx}"

            frame_to_image_id[frame_idx] = img_id
            image_id_to_frame[img_id] = frame_idx

            frame_obj = frame_provider.get_frame(frame_idx)
            raw_bytes = frame_obj.data.getvalue()

            images_payload.append({
                "image_id": img_id,
                "frame": frame_idx,
                "data": raw_bytes,
                "size_bytes": len(raw_bytes),
            })

        # 3. Annotations
        raw_annotations = get_task_data(task_id)
        shapes = raw_annotations.get("shapes", [])

        annotations_payload: List[Dict[str, Any]] = []
        shape_id_to_meta: Dict[str, Dict[str, Any]] = {}

        for shape in shapes:
            shape_type = shape.get("type")
            if shape_type != "rectangle":
                continue

            shape_id = str(shape.get("id"))
            frame_num = int(shape.get("frame", 0))
            img_id = frame_to_image_id.get(frame_num, f"frame_{frame_num}")
            label_id = shape.get("label_id")
            class_name = labels_map.get(label_id, "unknown")

            points = shape.get("points", [])
            if len(points) < 4:
                continue

            xtl, ytl, xbr, ybr = float(points[0]), float(points[1]), float(points[2]), float(points[3])
            w = max(0.0, xbr - xtl)
            h = max(0.0, ybr - ytl)

            ann_id = shape_id
            ann_entry = {
                "ann_id": ann_id,
                "image_id": img_id,
                "frame": frame_num,
                "class_name": class_name,
                "confidence": float(shape.get("score", 1.0) or 1.0),
                "bbox": {
                    "x": xtl,
                    "y": ytl,
                    "w": w,
                    "h": h,
                },
            }
            annotations_payload.append(ann_entry)
            shape_id_to_meta[ann_id] = {
                "shape_id": shape.get("id"),
                "frame": frame_num,
                "label_id": label_id,
                "class_name": class_name,
                "points": [xtl, ytl, xbr, ybr],
            }

        # 4. Job mapping for frames
        jobs_map: Dict[int, int] = {}
        from cvat.apps.engine.models import Job
        for job in Job.objects.filter(segment__task=db_task).select_related("segment"):
            seg = job.segment
            for f in range(seg.start_frame, seg.stop_frame + 1):
                jobs_map[f] = job.id

        return {
            "task_id": task_id,
            "task_name": db_task.name,
            "images": images_payload,
            "annotations": annotations_payload,
            "frame_to_image_id": frame_to_image_id,
            "image_id_to_frame": image_id_to_frame,
            "shape_id_to_meta": shape_id_to_meta,
            "jobs_map": jobs_map,
            "labels_map": labels_map,
        }
