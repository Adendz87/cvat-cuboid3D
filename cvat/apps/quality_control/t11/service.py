"""T11 Quality Assessment Execution and Aggregation Service with Redis persistence."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

import redis

logger = logging.getLogger("cvat.quality_control.t11")


def _get_redis() -> redis.Redis:
    host = os.environ.get("CVAT_REDIS_INMEM_HOST", "cvat_redis_inmem")
    port = int(os.environ.get("CVAT_REDIS_INMEM_PORT", 6379))
    return redis.Redis(host=host, port=port, db=0, decode_responses=True)


class QualityAssessmentService:
    """Manages assessment lifecycle, gRPC streaming, and Redis result persistence."""

    @classmethod
    def get_job_state(cls, job_id: str) -> Optional[Dict[str, Any]]:
        try:
            r = _get_redis()
            val = r.get(f"t11:job:{job_id}")
            return json.loads(val) if val else None
        except Exception as exc:
            logger.warning("Redis error getting job %s: %s", job_id, exc)
            return None

    @classmethod
    def save_job_state(cls, job_id: str, state: Dict[str, Any]) -> None:
        try:
            r = _get_redis()
            r.set(f"t11:job:{job_id}", json.dumps(state))
            task_id = state.get("task_id")
            if task_id:
                r.set(f"t11:task:{task_id}:latest", job_id)
        except Exception as exc:
            logger.warning("Redis error saving job %s: %s", job_id, exc)

    @classmethod
    def get_latest_job_for_task(cls, task_id: int) -> Optional[Dict[str, Any]]:
        try:
            r = _get_redis()
            latest_id = r.get(f"t11:task:{task_id}:latest")
            if latest_id:
                return cls.get_job_state(latest_id)
            return None
        except Exception as exc:
            logger.warning("Redis error getting latest job for task %s: %s", task_id, exc)
            return None

    @classmethod
    def run_assessment_async(cls, task_id: int, target_classes: Optional[List[str]] = None) -> str:
        """Trigger asynchronous assessment job."""
        job_id = f"t11_task_{task_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        run_id = f"run_{task_id}_{uuid.uuid4().hex[:6]}"

        initial_state = {
            "job_id": job_id,
            "run_id": run_id,
            "task_id": task_id,
            "target_classes": list(target_classes) if target_classes else [],
            "status": "QUEUED",
            "progress": {
                "images_total": 0,
                "images_sent": 0,
                "images_processed": 0,
                "annotations_total": 0,
                "annotations_evaluated": 0,
                "percent": 0.0,
                "message": "Initializing task data...",
            },
            "overview": None,
            "risk_ranking": [],
            "image_results": {},
            "review_queue": [],
            "error": None,
            "start_time": time.time(),
            "end_time": None,
            "duration_ms": 0,
        }

        cls.save_job_state(job_id, initial_state)

        thread = threading.Thread(
            target=cls._execute_evaluation,
            args=(job_id, run_id, task_id),
            daemon=True,
        )
        thread.start()
        return job_id

    @classmethod
    def _execute_evaluation(cls, job_id: str, run_id: str, task_id: int) -> None:
        client = None
        try:
            from .adapter import TaskDataAdapter
            from .client import T11Client
            from . import t11_pb2 as pb2

            job_state = cls.get_job_state(job_id) or {}
            job_state["status"] = "PREPARING"
            job_state["progress"]["message"] = "Extracting images and annotations from CVAT..."
            cls.save_job_state(job_id, job_state)

            # 1. Extract and adapt task data
            payload_data = TaskDataAdapter.extract_task_payload(task_id)
            images = payload_data["images"]
            annotations = payload_data["annotations"]
            frame_to_image_id = payload_data["frame_to_image_id"]
            image_id_to_frame = payload_data["image_id_to_frame"]
            shape_id_to_meta = payload_data["shape_id_to_meta"]
            jobs_map = payload_data["jobs_map"]
            labels_map = payload_data["labels_map"]

            job_state["status"] = "STREAMING"
            job_state["progress"]["images_total"] = len(images)
            job_state["progress"]["annotations_total"] = len(annotations)
            job_state["progress"]["message"] = f"Streaming {len(images)} images to T11 Evaluator..."
            cls.save_job_state(job_id, job_state)

            # 2. Connect to T11 and stream
            client = T11Client()
            t0 = time.time()

            raw_image_results: Dict[str, Any] = {}
            raw_ann_results: Dict[str, Any] = {}
            raw_missing_candidates: List[Any] = []
            final_job_result = None
            final_job_completed = None

            responses = client.evaluate_stream(
                job_id=job_id,
                run_id=run_id,
                images=images,
                annotations=annotations,
                dataset_name=f"cvat_task_{task_id}",
                target_classes=job_state.get("target_classes") or [],
            )

            last_save = time.time()
            for resp in responses:
                payload_type = resp.WhichOneof("payload")
                if payload_type == "acknowledgement":
                    ack = resp.acknowledgement
                    if ack.ack_type == pb2.AckType.ACK_IMAGE_RECEIVED:
                        job_state["progress"]["images_sent"] += 1
                elif payload_type == "progress":
                    prog = resp.progress
                    job_state["status"] = "PROCESSING"
                    job_state["progress"]["images_processed"] = prog.images_processed
                    if prog.images_total > 0:
                        job_state["progress"]["percent"] = round(
                            (prog.images_processed / prog.images_total) * 100, 1
                        )
                    if prog.message:
                        job_state["progress"]["message"] = prog.message
                elif payload_type == "image_result":
                    ir = resp.image_result
                    raw_image_results[ir.image_id] = ir
                elif payload_type == "annotation_result":
                    ar = resp.annotation_result
                    raw_ann_results[ar.ann_id] = ar
                elif payload_type == "missing_candidate":
                    mc = resp.missing_candidate
                    raw_missing_candidates.append(mc)
                elif payload_type == "job_result":
                    final_job_result = resp.job_result
                elif payload_type == "job_completed":
                    final_job_completed = resp.job_completed
                elif payload_type == "evaluation_error":
                    err = resp.evaluation_error
                    if err.is_fatal:
                        raise RuntimeError(f"T11 Evaluation Fatal Error [{err.error_code}]: {err.message}")

                if time.time() - last_save > 0.5:
                    cls.save_job_state(job_id, job_state)
                    last_save = time.time()

            elapsed_ms = int((time.time() - t0) * 1000)

            # 3. Transform into CVAT UI representation
            risk_ranking: List[Dict[str, Any]] = []
            high_risk_count = 0

            # Rank items from final_job_result or raw_ann_results
            scored_items = []
            if final_job_result and final_job_result.top_item_ids:
                for item_id in final_job_result.top_item_ids:
                    score = final_job_result.item_scores.get(item_id, 0.0)
                    reason = final_job_result.item_reason_codes.get(item_id, "FLAGGED")
                    scored_items.append((item_id, score, reason))
            else:
                for ann_id, ar in raw_ann_results.items():
                    scored_items.append((ann_id, ar.suspicion_score, ar.reason_code))
                for mc in raw_missing_candidates:
                    scored_items.append((mc.item_id, mc.suspicion_score, "MISSING"))
                scored_items.sort(key=lambda x: x[1], reverse=True)

            for item_id, score, reason in scored_items:
                is_missing = item_id.startswith("img:")
                if is_missing:
                    img_id = item_id[4:]
                    frame = image_id_to_frame.get(img_id, 0)
                    job_num = jobs_map.get(frame, 0)

                    mc_item = next((m for m in raw_missing_candidates if m.item_id == item_id or m.image_id == img_id), None)
                    model_bbox = None
                    pred_class = "object"
                    conf = 0.8
                    if mc_item:
                        model_bbox = {
                            "x": round(mc_item.model_bbox.x, 1),
                            "y": round(mc_item.model_bbox.y, 1),
                            "w": round(mc_item.model_bbox.w, 1),
                            "h": round(mc_item.model_bbox.h, 1),
                        }
                        pred_class = mc_item.predicted_class
                        conf = mc_item.prediction_confidence

                    risk_level = "HIGH" if score >= 0.7 else "MEDIUM"
                    if risk_level == "HIGH":
                        high_risk_count += 1

                    risk_ranking.append({
                        "item_id": item_id,
                        "type": "missing",
                        "frame": frame,
                        "image_id": img_id,
                        "job_id": job_num,
                        "ann_id": None,
                        "risk_score": round(score, 3),
                        "risk_level": risk_level,
                        "error_category": "MISSING",
                        "reason": f"AI detected unmatched '{pred_class}' ({conf:.2f}) without annotation",
                        "class_name": None,
                        "model_class": pred_class,
                        "confidence": round(conf, 2),
                        "iou": 0.0,
                        "human_bbox": None,
                        "model_bbox": model_bbox,
                        "target_url": f"/tasks/{task_id}/jobs/{job_num}?frame={frame}",
                    })
                else:
                    ann_id = item_id
                    ann_res = raw_ann_results.get(ann_id)
                    meta = shape_id_to_meta.get(ann_id, {})
                    frame = meta.get("frame", 0)
                    job_num = jobs_map.get(frame, 0)
                    class_name = meta.get("class_name", "unknown")
                    pts = meta.get("points", [0, 0, 0, 0])

                    human_bbox = {
                        "x": round(pts[0], 1),
                        "y": round(pts[1], 1),
                        "w": round(max(0, pts[2] - pts[0]), 1),
                        "h": round(max(0, pts[3] - pts[1]), 1),
                    }

                    model_bbox = None
                    pred_class = None
                    iou = 0.0
                    conf = 1.0

                    if ann_res and ann_res.evidence:
                        ev = ann_res.evidence
                        iou = round(ev.iou, 2)
                        conf = round(ev.prediction_confidence, 2)
                        pred_class = ev.predicted_class
                        model_bbox = {
                            "x": round(ev.model_bbox.x, 1),
                            "y": round(ev.model_bbox.y, 1),
                            "w": round(ev.model_bbox.w, 1),
                            "h": round(ev.model_bbox.h, 1),
                        }

                    risk_level = "HIGH" if score >= 0.7 else ("MEDIUM" if score >= 0.4 else "LOW")
                    if risk_level == "HIGH":
                        high_risk_count += 1

                    risk_ranking.append({
                        "item_id": ann_id,
                        "type": "annotation",
                        "frame": frame,
                        "image_id": frame_to_image_id.get(frame, f"frame_{frame}"),
                        "job_id": job_num,
                        "ann_id": ann_id,
                        "risk_score": round(score, 3),
                        "risk_level": risk_level,
                        "error_category": reason,
                        "reason": f"Class '{class_name}' suspicion: {reason.lower().replace('_', ' ')}",
                        "class_name": class_name,
                        "model_class": pred_class or class_name,
                        "confidence": conf,
                        "iou": iou,
                        "human_bbox": human_bbox,
                        "model_bbox": model_bbox,
                        "target_url": f"/tasks/{task_id}/jobs/{job_num}?frame={frame}",
                    })

            # Image results map
            image_results_map: Dict[str, Any] = {}
            for img_id, ir in raw_image_results.items():
                frame_idx = image_id_to_frame.get(img_id, 0)
                image_results_map[img_id] = {
                    "image_id": img_id,
                    "frame": frame_idx,
                    "job_id": jobs_map.get(frame_idx, 0),
                    "risk_level": pb2.RiskLevel.Name(ir.risk_level),
                    "suspicion_score": round(ir.suspicion_score, 3),
                    "error_ann_ids": list(ir.error_ann_ids),
                    "target_url": f"/tasks/{task_id}/jobs/{jobs_map.get(frame_idx, 0)}?frame={frame_idx}",
                }

            overview = {
                "total_images": len(images),
                "total_annotations": len(annotations),
                "total_errors_flagged": len([r for r in risk_ranking if r["risk_score"] > 0.3]),
                "high_risk_items": high_risk_count,
                "overall_risk": pb2.RiskLevel.Name(final_job_result.overall_risk) if final_job_result else "RISK_MEDIUM",
                "processing_duration_ms": final_job_completed.duration_ms if final_job_completed else elapsed_ms,
                "status": "COMPLETED",
            }

            review_queue = [r for r in risk_ranking if r["risk_score"] >= 0.3]

            job_state["status"] = "COMPLETED"
            job_state["end_time"] = time.time()
            job_state["duration_ms"] = overview["processing_duration_ms"]
            job_state["overview"] = overview
            job_state["risk_ranking"] = risk_ranking
            job_state["image_results"] = image_results_map
            job_state["review_queue"] = review_queue
            job_state["progress"]["percent"] = 100.0
            job_state["progress"]["message"] = "Assessment successfully completed."

            cls.save_job_state(job_id, job_state)
            logger.info("T11 assessment completed for task %s in %s ms", task_id, overview["processing_duration_ms"])

        except Exception as exc:
            logger.exception("Error executing T11 assessment for task %s: %s", task_id, exc)
            job_state = cls.get_job_state(job_id) or {}
            job_state["status"] = "FAILED"
            job_state["error"] = str(exc)
            job_state["progress"]["message"] = f"Failed: {exc}"
            cls.save_job_state(job_id, job_state)
        finally:
            if client:
                client.close()
