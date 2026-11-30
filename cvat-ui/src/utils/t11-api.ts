// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

export interface CVATLabel {
    id: number;
    name: string;
    color: string;
}

export interface T11Progress {
    images_total: number;
    images_sent: number;
    images_processed: number;
    annotations_total: number;
    annotations_evaluated: number;
    percent: number;
    message: string;
}

export interface T11Overview {
    total_images: number;
    total_annotations: number;
    total_errors_flagged: number;
    high_risk_items: number;
    overall_risk: string;
    processing_duration_ms: number;
    status: string;
}

export interface BoundingBox {
    x: number;
    y: number;
    w: number;
    h: number;
}

export interface T11RiskItem {
    item_id: string;
    type: 'annotation' | 'missing';
    frame: number;
    image_id: string;
    job_id: number;
    ann_id: string | null;
    risk_score: number;
    risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
    error_category: string;
    reason: string;
    class_name: string | null;
    model_class: string;
    confidence: number;
    iou: number;
    human_bbox: BoundingBox | null;
    model_bbox: BoundingBox | null;
    target_url: string;
}

export interface T11ResultsResponse {
    job_id: string;
    task_id: number;
    status: string;
    target_classes?: string[];
    overview: T11Overview;
    risk_ranking: T11RiskItem[];
    image_results: Record<string, any>;
    review_queue: T11RiskItem[];
    error?: string;
}

export interface T11StatusResponse {
    job_id?: string;
    task_id?: number;
    status: 'NOT_STARTED' | 'QUEUED' | 'PREPARING' | 'STREAMING' | 'PROCESSING' | 'COMPLETED' | 'FAILED';
    target_classes?: string[];
    progress?: T11Progress;
    error?: string;
    duration_ms?: number;
    message?: string;
}

function getCsrfToken(): string {
    const match = document.cookie.match(/csrftoken=([^;]+)/);
    return match ? match[1] : '';
}

export async function fetchTaskLabels(taskId: number): Promise<CVATLabel[]> {
    const res = await fetch(`/api/labels?task_id=${taskId}`);
    if (!res.ok) {
        throw new Error(`Failed to fetch task labels: ${res.status}`);
    }
    const data = await res.json();
    return data.results || [];
}

export async function triggerT11Evaluation(
    taskId: number,
    targetClasses?: string[],
): Promise<{ job_id: string; status: string; target_classes?: string[] }> {
    const res = await fetch(`/api/quality/t11/tasks/${taskId}/evaluate`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'X-CSRFToken': getCsrfToken(),
        },
        body: JSON.stringify(targetClasses && targetClasses.length > 0 ? { target_classes: targetClasses } : {}),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `Evaluation request failed with status ${res.status}`);
    }
    return res.json();
}

export async function fetchT11Status(taskId: number, jobId?: string): Promise<T11StatusResponse> {
    const url = `/api/quality/t11/tasks/${taskId}/status` + (jobId ? `?job_id=${encodeURIComponent(jobId)}` : '');
    const res = await fetch(url);
    if (!res.ok) {
        throw new Error(`Failed to fetch status: ${res.status}`);
    }
    return res.json();
}

export async function fetchT11Results(taskId: number, jobId?: string): Promise<T11ResultsResponse> {
    const url = `/api/quality/t11/tasks/${taskId}/results` + (jobId ? `?job_id=${encodeURIComponent(jobId)}` : '');
    const res = await fetch(url);
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `Failed to fetch results: ${res.status}`);
    }
    return res.json();
}
