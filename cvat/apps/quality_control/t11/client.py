"""T11 gRPC Client for CVAT Backend Integration."""
from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import grpc

from . import t11_pb2 as pb2
from . import t11_pb2_grpc as pb2_grpc

logger = logging.getLogger("cvat.quality_control.t11")


class T11Client:
    """gRPC Client for communicating directly with T11 Evaluator Service."""

    def __init__(
        self,
        target: Optional[str] = None,
        chunk_size: int = 1048576,  # 1 MB chunk size
        max_message_size_mb: int = 32,
    ) -> None:
        if not target:
            host = os.environ.get("T11_HOST", "host.docker.internal")
            port = os.environ.get("T11_PORT", "50051")
            target = f"{host}:{port}"
        self.target = target
        self.chunk_size = chunk_size
        max_bytes = max_message_size_mb * 1024 * 1024
        options = [
            ("grpc.max_receive_message_length", max_bytes),
            ("grpc.max_send_message_length", max_bytes),
        ]
        self.channel = grpc.insecure_channel(target, options=options)
        self.stub = pb2_grpc.T11EvaluatorStub(self.channel)

    def close(self) -> None:
        if self.channel:
            self.channel.close()

    def evaluate_stream(
        self,
        job_id: str,
        run_id: str,
        images: List[Dict[str, Any]],  # list of {"image_id": str, "data": bytes}
        annotations: List[Dict[str, Any]],  # list of {"ann_id": str, "image_id": str, "class_name": str, "bbox": {"x": float, "y": float, "w": float, "h": float}}
        dataset_name: str = "cvat_task",
        target_classes: Optional[List[str]] = None,
    ) -> Generator[pb2.EvaluateResponse, None, None]:
        """Execute evaluation over single bidirectional gRPC stream."""

        def request_generator() -> Generator[pb2.EvaluateRequest, None, None]:
            # Step 1: Send JobMetadata
            meta_kwargs: Dict[str, Any] = dict(
                job_id=job_id,
                run_id=run_id,
                dataset_name=dataset_name,
                total_images=len(images),
                total_annotations=len(annotations),
                client_id="cvat_backend",
            )
            if target_classes:
                meta_kwargs["target_classes"] = list(target_classes)
            meta = pb2.JobMetadata(**meta_kwargs)
            yield pb2.EvaluateRequest(job_metadata=meta)

            # Step 2: Stream raw binary ImageChunk messages (no base64)
            total_chunks_sent = 0
            for img_info in images:
                img_id = str(img_info["image_id"])
                file_bytes = img_info["data"]
                full_sha = hashlib.sha256(file_bytes).hexdigest()
                total_len = len(file_bytes)
                num_chunks = max(1, (total_len + self.chunk_size - 1) // self.chunk_size)

                for chunk_idx in range(num_chunks):
                    start = chunk_idx * self.chunk_size
                    end = min(total_len, start + self.chunk_size)
                    chunk_slice = file_bytes[start:end]
                    is_last = (chunk_idx == num_chunks - 1)

                    chunk_msg = pb2.ImageChunk(
                        image_id=img_id,
                        chunk_index=chunk_idx,
                        chunk_data=chunk_slice,
                        is_last=is_last,
                        total_chunks=num_chunks,
                        sha256=full_sha if is_last else "",
                    )
                    total_chunks_sent += 1
                    yield pb2.EvaluateRequest(image_chunk=chunk_msg)

            # Step 3: Stream Annotations in a Batch
            if annotations:
                ann_items = []
                for a in annotations:
                    bbox = a.get("bbox", {})
                    ann_items.append(
                        pb2.Annotation(
                            ann_id=str(a.get("ann_id", "")),
                            image_id=str(a.get("image_id", "")),
                            class_name=str(a.get("class_name", "")),
                            bbox=pb2.BoundingBox(
                                x=float(bbox.get("x", 0.0)),
                                y=float(bbox.get("y", 0.0)),
                                w=float(bbox.get("w", 0.0)),
                                h=float(bbox.get("h", 0.0)),
                            ),
                            confidence=float(a.get("confidence", 1.0)),
                        )
                    )
                batch_msg = pb2.AnnotationBatch(
                    batch_id=f"batch_{job_id}_01",
                    items=ann_items,
                )
                yield pb2.EvaluateRequest(annotation_batch=batch_msg)

            # Step 4: Send EndOfInput
            yield pb2.EvaluateRequest(
                end_of_input=pb2.EndOfInput(
                    images_sent=len(images),
                    chunks_sent=total_chunks_sent,
                    annotations_sent=len(annotations),
                )
            )

        # Step 5: Yield server responses
        response_iterator = self.stub.Evaluate(request_generator())
        for response in response_iterator:
            yield response
