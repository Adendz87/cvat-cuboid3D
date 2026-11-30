// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import React, { useCallback, useEffect, useState } from 'react';
import { useHistory, useParams } from 'react-router';
import { Row, Col } from 'antd/lib/grid';
import Card from 'antd/lib/card';
import Table from 'antd/lib/table';
import Tag from 'antd/lib/tag';
import Button from 'antd/lib/button';
import Typography from 'antd/lib/typography';
import Progress from 'antd/lib/progress';
import Tabs from 'antd/lib/tabs';
import Statistic from 'antd/lib/statistic';
import Alert from 'antd/lib/alert';
import Space from 'antd/lib/space';
import Select from 'antd/lib/select';
import Badge from 'antd/lib/badge';
import Tooltip from 'antd/lib/tooltip';
import notification from 'antd/lib/notification';
import {
    LeftOutlined,
    ReloadOutlined,
    SafetyCertificateOutlined,
    ExportOutlined,
    EyeOutlined,
    CheckCircleOutlined,
    WarningOutlined,
    FilterOutlined,
    CheckOutlined,
} from '@ant-design/icons';

import {
    fetchTaskLabels,
    fetchT11Results,
    fetchT11Status,
    triggerT11Evaluation,
    CVATLabel,
    T11Overview,
    T11Progress,
    T11ResultsResponse,
    T11RiskItem,
} from 'utils/t11-api';
import ImageDetailModal from './image-detail-modal';

const { Title, Text } = Typography;
const { Option } = Select;

export default function QualityAssessmentPage(): JSX.Element {
    const { tid } = useParams<{ tid: string }>();
    const taskId = parseInt(tid, 10);
    const history = useHistory();

    const [loading, setLoading] = useState<boolean>(true);
    const [evaluating, setEvaluating] = useState<boolean>(false);
    const [progress, setProgress] = useState<T11Progress | null>(null);
    const [statusText, setStatusText] = useState<string>('Initializing');
    const [results, setResults] = useState<T11ResultsResponse | null>(null);
    const [error, setError] = useState<string | null>(null);
    const [inspectedItem, setInspectedItem] = useState<T11RiskItem | null>(null);

    // Target class selection state
    const [availableLabels, setAvailableLabels] = useState<CVATLabel[]>([]);
    const [selectedClasses, setSelectedClasses] = useState<string[]>([]);
    const [labelsLoading, setLabelsLoading] = useState<boolean>(true);

    // Fetch dynamic task labels
    useEffect(() => {
        let isMounted = true;
        setLabelsLoading(true);
        fetchTaskLabels(taskId)
            .then((labels) => {
                if (isMounted) {
                    setAvailableLabels(labels);
                    setSelectedClasses(labels.map((l) => l.name));
                    setLabelsLoading(false);
                }
            })
            .catch((err) => {
                if (isMounted) {
                    loggerWarning(err);
                    setLabelsLoading(false);
                }
            });
        return () => {
            isMounted = false;
        };
    }, [taskId]);

    const loadData = useCallback(async () => {
        try {
            setError(null);
            const statusResp = await fetchT11Status(taskId);
            if (statusResp.status === 'NOT_STARTED') {
                setLoading(false);
                setEvaluating(false);
                return;
            }

            if (['QUEUED', 'PREPARING', 'STREAMING', 'PROCESSING'].includes(statusResp.status)) {
                setEvaluating(true);
                setProgress(statusResp.progress || null);
                setStatusText(statusResp.progress?.message || statusResp.status);
                setLoading(false);
                return;
            }

            if (statusResp.status === 'COMPLETED') {
                const resultsResp = await fetchT11Results(taskId);
                setResults(resultsResp);
                setEvaluating(false);
                setLoading(false);
                return;
            }

            if (statusResp.status === 'FAILED') {
                setError(statusResp.error || 'Evaluation failed on server');
                setEvaluating(false);
                setLoading(false);
            }
        } catch (err: any) {
            setError(err.message || 'Error communicating with T11 service');
            setLoading(false);
            setEvaluating(false);
        }
    }, [taskId]);

    useEffect(() => {
        loadData();
    }, [loadData]);

    // Polling while evaluating
    useEffect(() => {
        if (!evaluating) return undefined;

        const interval = setInterval(async () => {
            try {
                const statusResp = await fetchT11Status(taskId);
                if (statusResp.status === 'COMPLETED') {
                    setEvaluating(false);
                    const resultsResp = await fetchT11Results(taskId);
                    setResults(resultsResp);
                    notification.success({
                        message: 'T11 Assessment Complete',
                        description: `Evaluated ${resultsResp.overview.total_images} images and ${resultsResp.overview.total_annotations} annotations with Real YOLOv8n.`,
                    });
                } else if (statusResp.status === 'FAILED') {
                    setEvaluating(false);
                    setError(statusResp.error || 'Evaluation failed');
                } else {
                    setProgress(statusResp.progress || null);
                    setStatusText(statusResp.progress?.message || statusResp.status);
                }
            } catch (err: any) {
                loggerWarning(err);
            }
        }, 1000);

        return () => clearInterval(interval);
    }, [evaluating, taskId]);

    const handleRunEvaluation = async () => {
        if (selectedClasses.length === 0) {
            notification.warning({
                message: 'Class Selection Required',
                description: 'Please select at least one target class to evaluate.',
            });
            return;
        }

        try {
            setError(null);
            setEvaluating(true);
            setProgress({
                images_total: 0,
                images_sent: 0,
                images_processed: 0,
                annotations_total: 0,
                annotations_evaluated: 0,
                percent: 0,
                message: `Starting T11 Evaluation for [${selectedClasses.join(', ')}]...`,
            });
            await triggerT11Evaluation(taskId, selectedClasses);
        } catch (err: any) {
            setError(err.message || 'Failed to start evaluation');
            setEvaluating(false);
        }
    };

    const handleSelectAllClasses = () => {
        setSelectedClasses(availableLabels.map((l) => l.name));
    };

    const handleClearAllClasses = () => {
        setSelectedClasses([]);
    };

    const getCategoryTag = (category: string) => {
        const cat = (category || '').toLowerCase();
        let color = 'blue';
        if (cat.includes('duplicate')) color = 'purple';
        else if (cat.includes('class') || cat.includes('swap')) color = 'red';
        else if (cat.includes('shift') || cat.includes('box')) color = 'orange';
        else if (cat.includes('missing')) color = 'magenta';
        return <Tag color={color}>{category.toUpperCase()}</Tag>;
    };

    const getRiskTag = (level: string, score: number) => {
        let color = 'green';
        if (level === 'HIGH' || score >= 0.7) color = 'red';
        else if (level === 'MEDIUM' || score >= 0.4) color = 'orange';
        return <Tag color={color}>{level} ({(score * 100).toFixed(0)}%)</Tag>;
    };

    const columns = [
        {
            title: 'Risk Level',
            dataIndex: 'risk_score',
            key: 'risk_score',
            width: 140,
            sorter: (a: T11RiskItem, b: T11RiskItem) => a.risk_score - b.risk_score,
            defaultSortOrder: 'descend' as const,
            render: (score: number, record: T11RiskItem) => getRiskTag(record.risk_level, score),
        },
        {
            title: 'Category',
            dataIndex: 'error_category',
            key: 'error_category',
            width: 130,
            render: (cat: string) => getCategoryTag(cat),
        },
        {
            title: 'Location',
            key: 'location',
            width: 160,
            render: (_: any, record: T11RiskItem) => (
                <Space direction='vertical' size={2}>
                    <Text strong>Frame {record.frame}</Text>
                    <Text type='secondary' style={{ fontSize: 12 }}>
                        Image: {record.image_id}
                    </Text>
                </Space>
            ),
        },
        {
            title: 'Class Comparison',
            key: 'classes',
            width: 220,
            render: (_: any, record: T11RiskItem) => (
                <div>
                    <div>
                        Human: <Text strong>{record.class_name || 'None'}</Text>
                    </div>
                    <div>
                        AI YOLO:{' '}
                        <Text strong style={{ color: '#fa8c16' }}>
                            {record.model_class}
                        </Text>{' '}
                        ({record.confidence ? `${(record.confidence * 100).toFixed(0)}%` : 'matched'})
                    </div>
                </div>
            ),
        },
        {
            title: 'Reason',
            dataIndex: 'reason',
            key: 'reason',
            render: (reason: string) => <Text>{reason}</Text>,
        },
        {
            title: 'Actions',
            key: 'actions',
            width: 180,
            render: (_: any, record: T11RiskItem) => (
                <Space>
                    <Button
                        size='small'
                        icon={<EyeOutlined />}
                        onClick={() => setInspectedItem(record)}
                    >
                        Inspect
                    </Button>
                    <Button
                        size='small'
                        type='primary'
                        icon={<ExportOutlined />}
                        onClick={() => history.push(record.target_url)}
                    >
                        Review in CVAT
                    </Button>
                </Space>
            ),
        },
    ];

    // Render Target Class Selector component
    const renderClassSelector = (inline: boolean = false) => (
        <Space direction={inline ? 'horizontal' : 'vertical'} align={inline ? 'center' : 'start'} style={{ width: '100%' }}>
            <Space align='center'>
                <FilterOutlined style={{ color: '#1890ff' }} />
                <Text strong>Target Classes:</Text>
            </Space>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <Select
                    mode='multiple'
                    allowClear
                    loading={labelsLoading}
                    placeholder='Select classes to evaluate'
                    value={selectedClasses}
                    onChange={(vals) => setSelectedClasses(vals)}
                    style={{ minWidth: 260, maxWidth: 450 }}
                    disabled={evaluating}
                >
                    {availableLabels.map((lbl) => (
                        <Option key={lbl.name} value={lbl.name}>
                            <Badge color={lbl.color || '#1890ff'} text={lbl.name} />
                        </Option>
                    ))}
                </Select>
                <Button size='small' type='link' onClick={handleSelectAllClasses} disabled={evaluating}>
                    All
                </Button>
                <Button size='small' type='link' onClick={handleClearAllClasses} disabled={evaluating}>
                    Clear
                </Button>
            </div>
        </Space>
    );

    return (
        <div style={{ padding: '24px 32px', maxWidth: 1400, margin: '0 auto' }}>
            {/* Top Bar Navigation */}
            <Row justify='space-between' align='middle' style={{ marginBottom: 20 }}>
                <Col>
                    <Space size='middle'>
                        <Button
                            type='link'
                            icon={<LeftOutlined />}
                            onClick={() => history.push(`/tasks/${taskId}`)}
                        >
                            Back to Task #{taskId}
                        </Button>
                        <Title level={3} style={{ margin: 0 }}>
                            <SafetyCertificateOutlined style={{ color: '#1890ff', marginRight: 8 }} />
                            T11 Data Quality AI Assessment
                        </Title>
                    </Space>
                </Col>
                <Col>
                    <Space size='middle' align='center'>
                        {/* Target class selector on top bar */}
                        {renderClassSelector(true)}

                        <Button
                            icon={<ReloadOutlined />}
                            onClick={loadData}
                            disabled={evaluating}
                        >
                            Refresh
                        </Button>
                        <Tooltip
                            title={
                                selectedClasses.length === 0
                                    ? 'Select at least one class to evaluate'
                                    : `Run T11 inference for [${selectedClasses.join(', ')}]`
                            }
                        >
                            <Button
                                type='primary'
                                icon={<SafetyCertificateOutlined />}
                                onClick={handleRunEvaluation}
                                loading={evaluating}
                                disabled={selectedClasses.length === 0}
                            >
                                {evaluating ? 'Evaluating...' : 'Run Quality Assessment'}
                            </Button>
                        </Tooltip>
                    </Space>
                </Col>
            </Row>

            {error && (
                <Alert
                    type='error'
                    message='Evaluation Notice'
                    description={error}
                    showIcon
                    style={{ marginBottom: 20 }}
                />
            )}

            {/* Active Progress Card */}
            {evaluating && (
                <Card style={{ marginBottom: 24, borderColor: '#1890ff' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <Title level={4} style={{ margin: 0 }}>Assessment in Progress</Title>
                        <Space>
                            <Text strong>Target Classes:</Text>
                            {selectedClasses.map((cls) => (
                                <Tag key={cls} color='geekblue'>{cls}</Tag>
                            ))}
                        </Space>
                    </div>
                    <Text type='secondary' style={{ display: 'block', marginTop: 8 }}>{statusText}</Text>
                    <Progress
                        percent={progress?.percent || 10}
                        status='active'
                        strokeColor={{ from: '#108ee9', to: '#87d068' }}
                        style={{ marginTop: 12, marginBottom: 16 }}
                    />
                    <Row gutter={16}>
                        <Col span={6}>
                            <Statistic
                                title='Images Sent'
                                value={progress?.images_sent || 0}
                                suffix={`/ ${progress?.images_total || 55}`}
                            />
                        </Col>
                        <Col span={6}>
                            <Statistic
                                title='Images Processed'
                                value={progress?.images_processed || 0}
                                suffix={`/ ${progress?.images_total || 55}`}
                            />
                        </Col>
                        <Col span={6}>
                            <Statistic
                                title='Annotations Ingested'
                                value={progress?.annotations_total || 0}
                            />
                        </Col>
                        <Col span={6}>
                            <Statistic
                                title='AI Model'
                                value='Real YOLOv8n'
                                valueStyle={{ fontSize: 16, color: '#52c41a' }}
                            />
                        </Col>
                    </Row>
                </Card>
            )}

            {/* Completed Results Dashboard */}
            {results && !evaluating && (
                <>
                    {/* Quality Overview Statistics */}
                    <Row gutter={16} style={{ marginBottom: 16 }}>
                        <Col span={4}>
                            <Card bordered hoverable>
                                <Statistic
                                    title='Total Images'
                                    value={results.overview.total_images}
                                    prefix={<CheckCircleOutlined style={{ color: '#52c41a' }} />}
                                />
                            </Card>
                        </Col>
                        <Col span={4}>
                            <Card bordered hoverable>
                                <Statistic
                                    title='Total Annotations'
                                    value={results.overview.total_annotations}
                                />
                            </Card>
                        </Col>
                        <Col span={4}>
                            <Card bordered hoverable>
                                <Statistic
                                    title='Detected Errors'
                                    value={results.overview.total_errors_flagged}
                                    valueStyle={{ color: '#fa8c16' }}
                                    prefix={<WarningOutlined />}
                                />
                            </Card>
                        </Col>
                        <Col span={4}>
                            <Card bordered hoverable>
                                <Statistic
                                    title='High-Risk Items'
                                    value={results.overview.high_risk_items}
                                    valueStyle={{ color: '#f5222d' }}
                                />
                            </Card>
                        </Col>
                        <Col span={4}>
                            <Card bordered hoverable>
                                <Statistic
                                    title='Overall Risk'
                                    value={results.overview.overall_risk.replace('RISK_', '')}
                                    valueStyle={{
                                        color: results.overview.overall_risk === 'RISK_HIGH' ? '#f5222d' : '#fa8c16',
                                    }}
                                />
                            </Card>
                        </Col>
                        <Col span={4}>
                            <Card bordered hoverable>
                                <Statistic
                                    title='Inference Time'
                                    value={results.overview.processing_duration_ms}
                                    suffix='ms'
                                />
                            </Card>
                        </Col>
                    </Row>

                    {/* Target Classes Applied Banner */}
                    <Card size='small' style={{ marginBottom: 16, backgroundColor: '#f0f7ff', borderColor: '#bae7ff' }}>
                        <Row justify='space-between' align='middle'>
                            <Col>
                                <Space align='center'>
                                    <CheckOutlined style={{ color: '#1890ff' }} />
                                    <Text strong>Active Evaluated Classes:</Text>
                                    {results.target_classes && results.target_classes.length > 0 ? (
                                        results.target_classes.map((c) => (
                                            <Tag key={c} color='blue'>{c}</Tag>
                                        ))
                                    ) : (
                                        <Tag color='cyan'>ALL TASK CLASSES</Tag>
                                    )}
                                </Space>
                            </Col>
                            <Col>
                                <Text type='secondary' style={{ fontSize: 12 }}>
                                    Model: Real YOLOv8n (80 COCO classes conditioned) | Job: {results.job_id}
                                </Text>
                            </Col>
                        </Row>
                    </Card>

                    {/* Detailed Result Tabs */}
                    <Card>
                        <Tabs
                            defaultActiveKey='review_queue'
                            items={[
                                {
                                    key: 'review_queue',
                                    label: `Review Queue (${results.review_queue.length})`,
                                    children: (
                                        <>
                                            <div style={{ marginBottom: 12 }}>
                                                <Text type='secondary'>
                                                    Prioritized list of annotations and missing detections requiring human verification. Click &quot;Review in CVAT&quot; to jump directly to the exact frame and object in the annotation workspace.
                                                </Text>
                                            </div>
                                            <Table
                                                columns={columns}
                                                dataSource={results.review_queue}
                                                rowKey='item_id'
                                                pagination={{ pageSize: 10 }}
                                            />
                                        </>
                                    ),
                                },
                                {
                                    key: 'risk_ranking',
                                    label: `Full Risk Ranking (${results.risk_ranking.length})`,
                                    children: (
                                        <>
                                            <div style={{ marginBottom: 12 }}>
                                                <Text type='secondary'>
                                                    Comprehensive risk ranking across all evaluated candidates in Task #{taskId}, scored by T11 hierarchical error prioritization.
                                                </Text>
                                            </div>
                                            <Table
                                                columns={columns}
                                                dataSource={results.risk_ranking}
                                                rowKey='item_id'
                                                pagination={{ pageSize: 15 }}
                                            />
                                        </>
                                    ),
                                },
                            ]}
                        />
                    </Card>
                </>
            )}

            {!results && !evaluating && !loading && (
                <Card style={{ textAlign: 'center', padding: '48px 24px' }}>
                    <SafetyCertificateOutlined style={{ fontSize: 48, color: '#1890ff', marginBottom: 16 }} />
                    <Title level={4}>No Quality Assessment has been run yet</Title>
                    <Text type='secondary' style={{ display: 'block', marginBottom: 24, maxWidth: 560, margin: '0 auto 24px' }}>
                        Run the T11 post-label annotation quality assessment service using offline Real YOLOv8n inference to prioritize error review on class swaps, box shifts, duplicates, and missing detections.
                    </Text>

                    <div style={{ maxWidth: 480, margin: '0 auto 24px', textAlign: 'left', padding: 16, background: '#fafafa', borderRadius: 8, border: '1px solid #f0f0f0' }}>
                        {renderClassSelector(false)}
                    </div>

                    <Button
                        type='primary'
                        size='large'
                        icon={<SafetyCertificateOutlined />}
                        onClick={handleRunEvaluation}
                        disabled={selectedClasses.length === 0}
                    >
                        Start Quality Assessment
                    </Button>
                </Card>
            )}

            {/* Inspection Modal */}
            <ImageDetailModal
                visible={!!inspectedItem}
                item={inspectedItem}
                taskId={taskId}
                targetClasses={results?.target_classes || selectedClasses}
                onClose={() => setInspectedItem(null)}
            />
        </div>
    );
}

function loggerWarning(err: any): void {
    // Suppress console spam during polling
}
