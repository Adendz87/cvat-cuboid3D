// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import React, { useState } from 'react';
import Modal from 'antd/lib/modal';
import { Row, Col } from 'antd/lib/grid';
import Tag from 'antd/lib/tag';
import Typography from 'antd/lib/typography';
import Button from 'antd/lib/button';
import Space from 'antd/lib/space';
import { ExportOutlined } from '@ant-design/icons';
import { useHistory } from 'react-router';

import { T11RiskItem } from 'utils/t11-api';

const { Text } = Typography;

interface Props {
    visible: boolean;
    item: T11RiskItem | null;
    taskId: number;
    targetClasses?: string[];
    onClose: () => void;
}

export default function ImageDetailModal({ visible, item, taskId, targetClasses, onClose }: Props): JSX.Element | null {
    const history = useHistory();
    const [imgNaturalSize, setImgNaturalSize] = useState<{ w: number; h: number } | null>(null);

    if (!item) return null;

    const imageUrl = `/api/tasks/${taskId}/data?type=frame&number=${item.frame}&quality=original`;

    const getCategoryColor = (cat: string) => {
        const c = (cat || '').toLowerCase();
        if (c.includes('duplicate')) return 'purple';
        if (c.includes('class') || c.includes('swap')) return 'red';
        if (c.includes('shift') || c.includes('box')) return 'orange';
        if (c.includes('missing')) return 'magenta';
        return 'blue';
    };

    return (
        <Modal
            open={visible}
            onCancel={onClose}
            title={`Inspection: ${item.type === 'missing' ? 'Missing Candidate' : `Annotation #${item.ann_id}`} (Frame ${item.frame})`}
            width={960}
            footer={[
                <Button key='close' onClick={onClose}>
                    Close
                </Button>,
                <Button
                    key='navigate'
                    type='primary'
                    icon={<ExportOutlined />}
                    onClick={() => {
                        onClose();
                        history.push(item.target_url);
                    }}
                >
                    Open in CVAT Annotation Workspace
                </Button>,
            ]}
        >
            <Row gutter={[24, 24]}>
                <Col span={15}>
                    <div
                        style={{
                            position: 'relative',
                            width: '100%',
                            backgroundColor: '#1f1f1f',
                            borderRadius: 6,
                            overflow: 'hidden',
                            display: 'flex',
                            justifyContent: 'center',
                            alignItems: 'center',
                            minHeight: 300,
                        }}
                    >
                        <img
                            src={imageUrl}
                            alt={`Frame ${item.frame}`}
                            style={{ width: '100%', height: 'auto', display: 'block' }}
                            onLoad={(e) => {
                                const img = e.currentTarget;
                                setImgNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
                            }}
                        />

                        {imgNaturalSize && (
                            <svg
                                viewBox={`0 0 ${imgNaturalSize.w} ${imgNaturalSize.h}`}
                                style={{
                                    position: 'absolute',
                                    top: 0,
                                    left: 0,
                                    width: '100%',
                                    height: '100%',
                                    pointerEvents: 'none',
                                }}
                            >
                                {/* Human Annotation (Green) */}
                                {item.human_bbox && (
                                    <g>
                                        <rect
                                            x={item.human_bbox.x}
                                            y={item.human_bbox.y}
                                            width={item.human_bbox.w}
                                            height={item.human_bbox.h}
                                            fill='rgba(82, 196, 26, 0.2)'
                                            stroke='#52c41a'
                                            strokeWidth='2.5'
                                        />
                                        <text
                                            x={item.human_bbox.x + 2}
                                            y={Math.max(14, item.human_bbox.y - 4)}
                                            fill='#52c41a'
                                            fontSize='12'
                                            fontWeight='bold'
                                            style={{ textShadow: '0 0 4px #000' }}
                                        >
                                            Annotator: {item.class_name}
                                        </text>
                                    </g>
                                )}

                                {/* AI Detection (Orange dashed) */}
                                {item.model_bbox && item.model_bbox.w > 0 && (
                                    <g>
                                        <rect
                                            x={item.model_bbox.x}
                                            y={item.model_bbox.y}
                                            width={item.model_bbox.w}
                                            height={item.model_bbox.h}
                                            fill='rgba(250, 140, 22, 0.2)'
                                            stroke='#fa8c16'
                                            strokeWidth='2.5'
                                            strokeDasharray='5 3'
                                        />
                                        <text
                                            x={item.model_bbox.x + 2}
                                            y={item.model_bbox.y + item.model_bbox.h + 16}
                                            fill='#fa8c16'
                                            fontSize='12'
                                            fontWeight='bold'
                                            style={{ textShadow: '0 0 4px #000' }}
                                        >
                                            AI YOLO: {item.model_class} ({(item.confidence * 100).toFixed(0)}%)
                                        </text>
                                    </g>
                                )}
                            </svg>
                        )}
                    </div>

                    <div style={{ marginTop: 10, display: 'flex', gap: 20 }}>
                        <span style={{ color: '#52c41a', fontWeight: 'bold' }}>■ Annotator Box</span>
                        <span style={{ color: '#fa8c16', fontWeight: 'bold' }}>▢ AI Detection (Real YOLOv8n)</span>
                    </div>
                </Col>

                <Col span={9}>
                    <Space direction='vertical' size='middle' style={{ width: '100%' }}>
                        <div>
                            <Text type='secondary'>Error Category</Text>
                            <div>
                                <Tag color={getCategoryColor(item.error_category)} style={{ fontSize: 13, padding: '2px 8px', marginTop: 4 }}>
                                    {item.error_category.toUpperCase()}
                                </Tag>
                            </div>
                        </div>

                        <div>
                            <Text type='secondary'>Risk Level & Score</Text>
                            <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 4 }}>
                                <Tag color={item.risk_level === 'HIGH' ? 'red' : item.risk_level === 'MEDIUM' ? 'orange' : 'green'}>
                                    {item.risk_level}
                                </Tag>
                                <Text strong style={{ fontSize: 16 }}>
                                    {(item.risk_score * 100).toFixed(1)}%
                                </Text>
                            </div>
                        </div>

                        {targetClasses && targetClasses.length > 0 && (
                            <div>
                                <Text type='secondary'>Target Classes Conditioned</Text>
                                <div style={{ marginTop: 4 }}>
                                    {targetClasses.map((cls) => (
                                        <Tag key={cls} color='blue'>{cls}</Tag>
                                    ))}
                                </div>
                            </div>
                        )}

                        <div>
                            <Text type='secondary'>Reason</Text>
                            <div style={{ marginTop: 4, background: '#f5f5f5', padding: 8, borderRadius: 4 }}>
                                <Text>{item.reason}</Text>
                            </div>
                        </div>

                        <div>
                            <Text type='secondary'>Classification Comparison</Text>
                            <div style={{ marginTop: 4 }}>
                                <div>Human Label: <Text strong>{item.class_name || 'None (Missing)'}</Text></div>
                                <div>Model Detected: <Text strong style={{ color: '#fa8c16' }}>{item.model_class} ({(item.confidence * 100).toFixed(0)}% conf)</Text></div>
                                {item.iou > 0 && <div>Box IoU: <Text strong>{(item.iou * 100).toFixed(1)}%</Text></div>}
                            </div>
                        </div>

                        <div>
                            <Text type='secondary'>Location</Text>
                            <div style={{ marginTop: 4 }}>
                                <div>Frame: <Text strong>{item.frame}</Text> (Image: {item.image_id})</div>
                                <div>Job: <Text strong>#{item.job_id}</Text></div>
                            </div>
                        </div>
                    </Space>
                </Col>
            </Row>
        </Modal>
    );
}
