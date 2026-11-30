"""DRF Views for T11 Quality Assessment in CVAT."""
from __future__ import annotations

import logging
from typing import List, Optional
from rest_framework import status
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response

from cvat.apps.engine.models import Task

logger = logging.getLogger("cvat.quality_control.t11")


@api_view(["POST"])
@permission_classes([IsAuthenticated])
def trigger_evaluation(request, pk: int):
    """Trigger T11 Quality Assessment for Task pk.

    Optional body:
        {
            "target_classes": ["person"]   // limit YOLO inference to these classes
        }
    """
    try:
        task = Task.objects.get(pk=pk)
    except Task.DoesNotExist:
        return Response({"error": f"Task {pk} not found"}, status=status.HTTP_404_NOT_FOUND)

    if not task.data or task.data.size == 0:
        return Response({"error": "Task has no images to evaluate"}, status=status.HTTP_400_BAD_REQUEST)

    # Parse optional target_classes from request body
    target_classes: Optional[List[str]] = None
    if request.data and "target_classes" in request.data:
        raw = request.data["target_classes"]
        if not isinstance(raw, list):
            return Response(
                {"error": "target_classes must be a list of strings"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        if not all(isinstance(c, str) for c in raw):
            return Response(
                {"error": "Each entry in target_classes must be a string"},
                status=status.HTTP_400_BAD_REQUEST,
            )
        target_classes = [c.strip() for c in raw if c.strip()]

    # Validate that T11 runtime dependencies are available before queueing
    try:
        from .service import QualityAssessmentService
        from .client import T11Client
    except ImportError as exc:
        logger.exception("T11 Quality Assessment runtime dependencies not available: %s", exc)
        return Response(
            {"error": f"T11 runtime dependencies unavailable: {exc}"},
            status=status.HTTP_500_INTERNAL_SERVER_ERROR,
        )

    job_id = QualityAssessmentService.run_assessment_async(pk, target_classes=target_classes)
    return Response({
        "job_id": job_id,
        "task_id": pk,
        "status": "QUEUED",
        "target_classes": target_classes or [],
        "message": f"T11 Quality Assessment started for task {pk}",
    }, status=status.HTTP_202_ACCEPTED)


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def get_evaluation_status(request, pk: int):
    """Get status and progress of evaluation for Task pk."""
    from .service import QualityAssessmentService

    job_id = request.query_params.get("job_id")
    if job_id:
        job_state = QualityAssessmentService.get_job_state(job_id)
    else:
        job_state = QualityAssessmentService.get_latest_job_for_task(pk)

    if not job_state:
        return Response({
            "status": "NOT_STARTED",
            "message": "No quality assessment has been run yet for this task",
        }, status=status.HTTP_200_OK)

    return Response({
        "job_id": job_state["job_id"],
        "task_id": job_state["task_id"],
        "status": job_state["status"],
        "target_classes": job_state.get("target_classes", []),
        "progress": job_state["progress"],
        "error": job_state.get("error"),
        "duration_ms": job_state.get("duration_ms", 0),
    }, status=status.HTTP_200_OK)


@api_view(["GET"])
@permission_classes([IsAuthenticated])
def get_evaluation_results(request, pk: int):
    """Get full evaluation results for Task pk."""
    from .service import QualityAssessmentService

    job_id = request.query_params.get("job_id")
    if job_id:
        job_state = QualityAssessmentService.get_job_state(job_id)
    else:
        job_state = QualityAssessmentService.get_latest_job_for_task(pk)

    if not job_state:
        return Response({
            "error": "No assessment results available for this task",
        }, status=status.HTTP_404_NOT_FOUND)

    if job_state["status"] not in ("COMPLETED", "FAILED"):
        return Response({
            "job_id": job_state["job_id"],
            "task_id": pk,
            "status": job_state["status"],
            "progress": job_state["progress"],
            "message": "Assessment is still in progress",
        }, status=status.HTTP_202_ACCEPTED)

    if job_state["status"] == "FAILED":
        return Response({
            "job_id": job_state["job_id"],
            "task_id": pk,
            "status": "FAILED",
            "error": job_state.get("error", "Unknown evaluation error"),
        }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    return Response({
        "job_id": job_state["job_id"],
        "task_id": pk,
        "status": job_state["status"],
        "target_classes": job_state.get("target_classes", []),
        "overview": job_state["overview"],
        "risk_ranking": job_state["risk_ranking"],
        "image_results": job_state["image_results"],
        "review_queue": job_state["review_queue"],
    }, status=status.HTTP_200_OK)
