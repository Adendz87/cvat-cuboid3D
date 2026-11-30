// Copyright (C) 2020-2022 Intel Corporation
// Copyright (C) CVAT.ai Corporation
//
// SPDX-License-Identifier: MIT

import './styles.scss';
import React, { useEffect, useState } from 'react';
import { Row, Col } from 'antd/lib/grid';
import Select from 'antd/lib/select';
import Text from 'antd/lib/typography/Text';
import InputNumber from 'antd/lib/input-number';
import Button from 'antd/lib/button';
import Switch from 'antd/lib/switch';
import Tag from 'antd/lib/tag';
import Radio from 'antd/lib/radio';
import Checkbox from 'antd/lib/checkbox';
import Input from 'antd/lib/input';
import notification from 'antd/lib/notification';
import { QuestionCircleOutlined } from '@ant-design/icons';

import CVATTooltip from 'components/common/cvat-tooltip';
import { clamp } from 'utils/math';
import {
    MLModel, ModelKind, DimensionType, Label, LabelType,
} from 'cvat-core-wrapper';
import { type Canvas } from 'cvat-canvas-wrapper';

import LabelsMapperComponent, { LabelInterface, FullMapping } from './labels-mapper';
import RegionOfInterestInputComponent from './region-of-interest-input';
import ModelSelectorDropdownContent from './model-selector-dropdown-content';

export type RegionOfInterest = NonNullable<AnnotateTaskRequestBody['roi']> | null;

interface Props {
    withCleanup: boolean;
    models: MLModel[];
    labels: Label[];
    dimension: DimensionType;
    frameWidth?: number;
    frameHeight?: number;
    canvasInstance?: Canvas;
    onRegionOfInterestChange?: (regionOfInterest: RegionOfInterest) => void;
    runInference(model: MLModel, body: object): void;
}

type ServerMapping = Record<string, {
    name: string;
    id?: number;
    prompt?: string;
    attributes: Record<string, string>;
    sublabels?: ServerMapping;
}>;

export interface AnnotateTaskRequestBody {
    type: 'annotate_task';
    mapping: ServerMapping;
    cleanup: boolean;
    conv_mask_to_poly: boolean;
    threshold?: number;
    roi?: [number, number, number, number];
    output_shapes?: 'both' | 'mask' | 'rectangle';
}

function convertMappingToServer(mapping: FullMapping, customPrompts?: Record<string, string>): ServerMapping {
    return mapping.reduce<ServerMapping>((acc, [modelLabel, taskLabel, attributesMapping, subMapping]) => (
        {
            ...acc,
            [modelLabel.name]: {
                name: taskLabel.name,
                id: (taskLabel as any).id,
                attributes: attributesMapping.reduce<Record<string, string>>((attrAcc, val) => {
                    if (val[0]?.name && val[1]?.name) {
                        // eslint-disable-next-line no-param-reassign
                        attrAcc[val[0].name] = val[1].name;
                    }
                    return attrAcc;
                }, {}),
                ...(customPrompts && customPrompts[taskLabel.name] ? { prompt: customPrompts[taskLabel.name] } : {}),
                ...(subMapping.length ? { sublabels: convertMappingToServer(subMapping, customPrompts) } : {}),
            },
        }
    ), {});
}

function DetectorRunner(props: Props): JSX.Element {
    const {
        models, withCleanup, labels, dimension, runInference,
        frameWidth, frameHeight, canvasInstance, onRegionOfInterestChange,
    } = props;

    const [modelID, setModelID] = useState<string | null>(null);
    const [threshold, setThreshold] = useState<number>(0.5);
    const [distance, setDistance] = useState<number>(50);
    const [cleanup, setCleanup] = useState<boolean>(false);
    const [mapping, setMapping] = useState<FullMapping>([]);
    const [convertMasksToPolygons, setConvertMasksToPolygons] = useState<boolean>(false);
    const [detectorThreshold, setDetectorThreshold] = useState<number | null>(null);
    const [modelLabels, setModelLabels] = useState<LabelInterface[]>([]);
    const [taskLabels, setTaskLabels] = useState<LabelInterface[]>([]);
    const [selectedDynamicLabels, setSelectedDynamicLabels] = useState<string[]>([]);
    const [customPrompts, setCustomPrompts] = useState<Record<string, string>>({});
    const [outputShapeType, setOutputShapeType] = useState<'both' | 'mask' | 'rectangle'>('both');
    const [regionOfInterest, setRegionOfInterest] = useState<RegionOfInterest>(null);

    const model = models.find((_model): boolean => _model.id === modelID);
    const isDetector = model?.kind === ModelKind.DETECTOR;
    const isReId = model?.kind === ModelKind.REID;
    const showROI = isDetector && dimension === DimensionType.DIMENSION_2D;
    const convertMasks2PolygonVisible = isDetector &&
        [LabelType.ANY, LabelType.MASK].includes(model.returnType);

    const buttonEnabled = model && (isReId || (isDetector && mapping.length));

    useEffect(() => {
        const converted = labels.map((label) => ({
            id: label.id,
            name: label.name,
            type: label.type,
            color: label.color,
            attributes: label.attributes.map((attr) => ({
                name: attr.name,
                input_type: attr.inputType,
                values: [...attr.values],
            })),
            sublabels: (label.structure?.sublabels || []).map((sublabel) => ({
                id: sublabel.id,
                name: sublabel.name,
                type: sublabel.type,
                color: sublabel.color,
                attributes: sublabel.attributes.map((attr) => ({
                    name: attr.name,
                    input_type: attr.inputType,
                    values: [...attr.values],
                })),
            })),
        }));

        setTaskLabels(converted);
        if (model) {
            if (model.dynamic || !model.labels.length) {
                setModelLabels([]);
                setSelectedDynamicLabels([]);
                setCustomPrompts({});
                setMapping([]);
            } else {
                setModelLabels(model.labels);
            }
        } else {
            setModelLabels([]);
            setSelectedDynamicLabels([]);
            setCustomPrompts({});
            setMapping([]);
        }
    }, [labels, model]);

    const onChangeDynamicLabels = (selectedNames: string[]) => {
        setSelectedDynamicLabels(selectedNames);

        const updatedMapping: FullMapping = selectedNames.map((val) => {
            const targetLabel = taskLabels.find((l) => l.name === val) || {
                name: val,
                type: LabelType.ANY,
            };
            return [targetLabel, targetLabel, [], []];
        });
        setMapping(updatedMapping);
    };

    const dynamicTagRender = (props: any) => {
        const {
            label, value, closable, onClose,
        } = props;
        const taskLabel = taskLabels.find((l) => l.name === value);
        const color = taskLabel?.color || '#1890ff';
        const onPreventMouseDown = (event: React.MouseEvent<HTMLSpanElement>) => {
            event.preventDefault();
            event.stopPropagation();
        };
        return (
            <Tag
                color={color}
                onMouseDown={onPreventMouseDown}
                closable={closable}
                onClose={onClose}
                style={{
                    marginRight: 4,
                    display: 'inline-flex',
                    alignItems: 'center',
                    padding: '1px 6px',
                    borderRadius: 3,
                }}
            >
                <span
                    style={{
                        display: 'inline-block',
                        width: 10,
                        height: 10,
                        backgroundColor: color,
                        borderRadius: 2,
                        border: '1px solid rgba(255, 255, 255, 0.7)',
                        marginRight: 4,
                    }}
                />
                <span style={{ fontWeight: 600 }}>{label}</span>
            </Tag>
        );
    };

    const onCustomPromptChange = (labelName: string, prompt: string) => {
        setCustomPrompts((prev) => ({
            ...prev,
            [labelName]: prompt,
        }));
    };

    useEffect(() => {
        if (!showROI) {
            setRegionOfInterest(null);
        }
    }, [showROI]);

    useEffect(() => {
        if (onRegionOfInterestChange) {
            onRegionOfInterestChange(regionOfInterest);
        }
    }, [regionOfInterest]);

    return (
        <div className='cvat-run-model-content'>
            <Row justify='start'>
                <Col>
                    <Text className='cvat-text-color'>Model</Text>
                </Col>
            </Row>
            <Row align='middle'>
                <Col span={24}>
                    <Select
                        dropdownRender={(menu) => <ModelSelectorDropdownContent>{menu}</ModelSelectorDropdownContent>}
                        placeholder={dimension === DimensionType.DIMENSION_2D ? 'Select a model' : 'No models available'}
                        disabled={dimension !== DimensionType.DIMENSION_2D}
                        style={{ width: '100%' }}
                        onChange={(_modelID: string): void => {
                            setModelID(_modelID);
                        }}
                    >
                        {models.map(
                            (_model: MLModel): JSX.Element => (
                                <Select.Option value={_model.id} key={_model.id}>
                                    {_model.name}
                                </Select.Option>
                            ),
                        )}
                    </Select>
                </Col>
            </Row>
            {isDetector && (model.dynamic || !model.labels.length) ? (
                <div style={{ marginTop: 16 }}>
                    <div className='cvat-detector-runner-mapping-header'>
                        <Text strong>Select Task Labels for SAM3 Inference:</Text>
                        <CVATTooltip title='Select one or multiple task labels. SAM3 text prompt defaults to the label name, but you can enter custom text prompts if needed without altering the target label ID.'>
                            <QuestionCircleOutlined className='cvat-info-circle-icon' />
                        </CVATTooltip>
                    </div>
                    {taskLabels.length === 0 ? (
                        <div style={{ marginTop: 8, padding: 12, backgroundColor: '#fffbe6', border: '1px solid #ffe58f', borderRadius: 4 }}>
                            <Text type='warning'>This task has no labels configured. Please add labels in Task Settings before running Automatic Annotation.</Text>
                        </div>
                    ) : (
                        <>
                            <div style={{ marginTop: 8 }}>
                                <Select
                                    mode='multiple'
                                    placeholder='Select one or multiple task labels'
                                    value={selectedDynamicLabels}
                                    style={{ width: '100%' }}
                                    tagRender={dynamicTagRender}
                                    onChange={onChangeDynamicLabels}
                                    optionFilterProp='label'
                                >
                                    {taskLabels.map((lbl) => (
                                        <Select.Option key={lbl.id ?? lbl.name} value={lbl.name} label={lbl.name}>
                                            <div style={{ display: 'flex', alignItems: 'center' }}>
                                                <span
                                                    style={{
                                                        display: 'inline-block',
                                                        width: 12,
                                                        height: 12,
                                                        backgroundColor: lbl.color,
                                                        borderRadius: 2,
                                                        border: '1px solid rgba(0, 0, 0, 0.25)',
                                                        marginRight: 8,
                                                    }}
                                                />
                                                <Text strong>{lbl.name}</Text>
                                            </div>
                                        </Select.Option>
                                    ))}
                                </Select>
                            </div>
                            {selectedDynamicLabels.length > 0 && (
                                <div style={{ marginTop: 10 }}>
                                    <Text type='secondary' style={{ fontSize: 12 }}>
                                        Custom text prompts (optional, defaults to label name):
                                    </Text>
                                    <div style={{ marginTop: 4, display: 'flex', flexDirection: 'column', gap: 6 }}>
                                        {selectedDynamicLabels.map((lbl) => (
                                            <Input
                                                key={lbl}
                                                size='small'
                                                addonBefore={
                                                    <span style={{ display: 'inline-flex', alignItems: 'center' }}>
                                                        <span
                                                            style={{
                                                                display: 'inline-block',
                                                                width: 10,
                                                                height: 10,
                                                                backgroundColor: taskLabels.find((l) => l.name === lbl)?.color,
                                                                borderRadius: 2,
                                                                marginRight: 6,
                                                            }}
                                                        />
                                                        {lbl}:
                                                    </span>
                                                }
                                                placeholder={`Prompt: ${lbl}`}
                                                value={customPrompts[lbl] || ''}
                                                onChange={(e) => onCustomPromptChange(lbl, e.target.value)}
                                            />
                                        ))}
                                    </div>
                                </div>
                            )}
                            {!selectedDynamicLabels.length && (
                                <div style={{ marginTop: 6 }}>
                                    <Text type='warning'>Please select at least one label before running automatic annotation.</Text>
                                </div>
                            )}
                        </>
                    )}
                    <div style={{ marginTop: 16 }}>
                        <Text strong>Output Shape Type:</Text>
                        <CVATTooltip title='Choose whether to generate segmentation masks, bounding boxes, or both (grouped together).'>
                            <QuestionCircleOutlined className='cvat-info-circle-icon' style={{ marginLeft: 4 }} />
                        </CVATTooltip>
                        <div style={{ marginTop: 6 }}>
                            <Radio.Group
                                value={outputShapeType}
                                onChange={(e) => setOutputShapeType(e.target.value)}
                            >
                                <Radio value='both'>Both (Mask + BBox)</Radio>
                                <Radio value='mask'>Mask / Polygon only</Radio>
                                <Radio value='rectangle'>Bounding Box only</Radio>
                            </Radio.Group>
                        </div>
                    </div>
                </div>
            ) : isDetector ? (
                <div>
                    <div className='cvat-detector-runner-mapping-header'>
                        <Text>Setup mapping between labels and attributes</Text>
                        <CVATTooltip title='Each class, or attribute that model may predict, may be mapped to a label or attribute of the current specification'>
                            <QuestionCircleOutlined className='cvat-info-circle-icon' />
                        </CVATTooltip>
                    </div>
                    <LabelsMapperComponent
                        key={modelID} // rerender when model switched
                        onUpdateMapping={(_mapping: FullMapping) => setMapping(_mapping)}
                        modelLabels={modelLabels}
                        taskLabels={taskLabels}
                    />
                </div>
            ) : null}
            {isDetector && (
                <div className='cvat-detector-runner-threshold-wrapper'>
                    <div>
                        <Text>Threshold</Text>
                        <CVATTooltip title='Minimum confidence threshold for detections. Leave empty to use the default value specified in the model settings'>
                            <QuestionCircleOutlined className='cvat-info-circle-icon' />
                        </CVATTooltip>
                    </div>
                    <Row align='middle' justify='start'>
                        <Col>
                            <InputNumber
                                min={0.01}
                                step={0.01}
                                max={1}
                                value={detectorThreshold}
                                onChange={(value: number | null) => {
                                    setDetectorThreshold(value);
                                }}
                            />
                        </Col>
                    </Row>
                </div>
            )}
            {showROI && (
                <RegionOfInterestInputComponent
                    frameWidth={frameWidth}
                    frameHeight={frameHeight}
                    canvasInstance={canvasInstance}
                    onSubmit={setRegionOfInterest}
                />
            )}
            {convertMasks2PolygonVisible && (
                <div className='cvat-detector-runner-convert-masks-to-polygons-wrapper'>
                    <Switch
                        checked={convertMasksToPolygons}
                        onChange={(checked: boolean) => {
                            setConvertMasksToPolygons(checked);
                        }}
                    />
                    <Text>Convert masks to polygons</Text>
                </div>
            )}
            {isDetector && withCleanup && (
                <div className='cvat-detector-runner-clean-previous-annotations-wrapper'>
                    <Switch
                        checked={cleanup}
                        onChange={(checked: boolean): void => setCleanup(checked)}
                    />
                    <Text>Clean previous annotations</Text>
                </div>
            )}
            {isReId ? (
                <div>
                    <Row align='middle' justify='start'>
                        <Col>
                            <Text>Threshold</Text>
                        </Col>
                        <Col offset={1}>
                            <CVATTooltip title='Minimum similarity value for shapes that can be merged'>
                                <InputNumber
                                    min={0.01}
                                    step={0.01}
                                    max={1}
                                    value={threshold}
                                    onChange={(value: number | undefined | string | null) => {
                                        if (typeof value !== 'undefined' && value !== null) {
                                            setThreshold(clamp(+value, 0.01, 1));
                                        }
                                    }}
                                />
                            </CVATTooltip>
                        </Col>
                    </Row>
                    <Row align='middle' justify='start'>
                        <Col>
                            <Text>Maximum distance</Text>
                        </Col>
                        <Col offset={1}>
                            <CVATTooltip title='Maximum distance between shapes that can be merged'>
                                <InputNumber
                                    placeholder='Threshold'
                                    min={1}
                                    value={distance}
                                    onChange={(value: number | undefined | string | null) => {
                                        if (typeof value !== 'undefined' && value !== null) {
                                            setDistance(+value);
                                        }
                                    }}
                                />
                            </CVATTooltip>
                        </Col>
                    </Row>
                </div>
            ) : null}
            <Row align='middle' justify='end'>
                <Col>
                    <Button
                        className='cvat-inference-run-button'
                        disabled={!buttonEnabled}
                        type='primary'
                        onClick={() => {
                            if (!model) return;
                            const serverMapping = convertMappingToServer(mapping, customPrompts);
                            if (model.kind === ModelKind.DETECTOR) {
                                const body: AnnotateTaskRequestBody = {
                                    type: 'annotate_task',
                                    mapping: serverMapping,
                                    cleanup,
                                    conv_mask_to_poly: convertMasksToPolygons,
                                    output_shapes: outputShapeType,
                                    ...(detectorThreshold !== null ? { threshold: detectorThreshold } : {}),
                                    ...(regionOfInterest ? { roi: regionOfInterest } : {}),
                                };

                                runInference(model, body);
                            } else if (model.kind === ModelKind.REID) {
                                runInference(model, { threshold, max_distance: distance });
                            }
                        }}
                    >
                        Annotate
                    </Button>
                </Col>
            </Row>
        </div>
    );
}

export default React.memo(DetectorRunner);
