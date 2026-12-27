# dataset settings
dataset_type = 'CocoDataset'
dataset_type_fusion = 'CocoFusionDataset'
dataset_type_train = 'ODVGDataset'
dataset_type_train_fusion = 'ODVGFusionDataset'

backend_args = None
lang_model_name = '/path/to/bert/weights/bert-base-uncased'

# dataset settings
train_base_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name=lang_model_name,
        num_sample_negative=85,
        max_tokens=256),
]

train_visible_pipeline = train_base_pipeline + [
    dict(
        type='PackDetInputs_Fusion',
        source = 'visible',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]

train_thermal_pipeline = train_base_pipeline + [
    dict(
        type='PackDetInputs_Fusion',
        source = 'thermal',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]

train_fusion_pipeline = [
    dict(type='LoadImageFromFile_Fusion', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip_Fusion', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    resize_type= 'Resize_Fusion',
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    resize_type='Resize_Fusion',
                    keep_ratio=True),
                dict(
                    type='RandomCrop_Fusion',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                            (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                            (736, 1333), (768, 1333), (800, 1333)],
                    resize_type='Resize_Fusion',
                    keep_ratio=True)
            ]
        ]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(
        type='RandomSamplingNegPos',
        tokenizer_name=lang_model_name,
        num_sample_negative=85,
        max_tokens=256),
    dict(
        type='PackDetInputs_Fusion',
        source = 'fusion',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities', 'tokens_positive', 'dataset_mode'))
]


test_base_pipeline = [
    dict(
        type='LoadImageFromFile', backend_args=None),   # imdecode_backend='pillow'
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True,
        ),  # backend='pillow'
    dict(type='LoadAnnotations', with_bbox=True)
]

test_visible_pipeline = test_base_pipeline + [
    dict(
        type='PackDetInputs_Fusion',
        source='visible',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

test_thermal_pipeline = test_base_pipeline + [
    dict(
        type='PackDetInputs_Fusion',
        source='thermal',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]

test_fusion_pipeline = [
    dict(
        type='LoadImageFromFile_Fusion', backend_args=None),    # imdecode_backend='pillow'
    dict(
        type='Resize_Fusion',
        scale=(800, 1333),
        keep_ratio=True
        ),  # backend='pillow'
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs_Fusion',
        source = 'fusion',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive'))
]



# ===========DroneVehicle visible=============
data_root = 'data/DroneVehicle/'
metainfo = dict(
    classes = ('car', 'truck', 'bus', 'van', 'freight car')
)
DroneVehicle_v_train_dataset=dict(
    type=dataset_type_train,
    data_root=data_root,
    ann_file='annotations/train_visible.json',
    label_map_file='annotations/label_map.json',
    data_prefix=dict(img='images/train/visible/'),
    filter_cfg=dict(filter_empty_gt=True),
    pipeline=train_visible_pipeline,
    return_classes=True,
    backend_args=backend_args)
DroneVehicle_v_val_dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val_visible.json',
        data_prefix=dict(img='images/val/visible/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_visible_pipeline,
        return_classes=True,
        backend_args=backend_args)
DroneVehicle_v_val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val_visible.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)
DroneVehicle_v_test_dataset=dict(   # 可选
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/test_visible.json',
        data_prefix=dict(img='images/test/visible/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_visible_pipeline,
        return_classes=True,
        backend_args=backend_args)
DroneVehicle_v_test_evaluator = dict(   # 可选
    type='CocoMetric',
    ann_file=data_root + 'annotations/test_visible.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)

# ===========DroneVehicle thermal=============
DroneVehicle_t_train_dataset=dict(
    type=dataset_type_train,
    data_root=data_root,
    ann_file='annotations/train_thermal.json',
    label_map_file='annotations/label_map.json',
    data_prefix=dict(img='images/train/thermal/'),
    filter_cfg=dict(filter_empty_gt=True),
    pipeline=train_thermal_pipeline,
    return_classes=True,
    backend_args=backend_args)
DroneVehicle_t_val_dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val_thermal.json',
        data_prefix=dict(img='images/val/thermal/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_thermal_pipeline,
        return_classes=True,
        backend_args=backend_args)
DroneVehicle_t_val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val_thermal.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)
DroneVehicle_t_test_dataset=dict(   #可选
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/test_thermal.json',
        data_prefix=dict(img='images/test/thermal/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_thermal_pipeline,
        return_classes=True,
        backend_args=backend_args)
DroneVehicle_t_test_evaluator = dict(   #可选
    type='CocoMetric',
    ann_file=data_root + 'annotations/test_thermal.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)

# ===========DroneVehicle fusion=============
DroneVehicle_f_train_dataset=dict(
    type=dataset_type_train_fusion,
    data_root=data_root,
    ann_file='annotations/train_thermal.json',
    label_map_file='annotations/label_map.json',
    data_prefix=dict(img='images/train/visible/', img_ir='images/train/thermal/'),
    filter_cfg=dict(filter_empty_gt=True),
    pipeline=train_fusion_pipeline,
    return_classes=True,
    backend_args=backend_args)
DroneVehicle_f_val_dataset=dict(
        type=dataset_type_fusion,
        data_root=data_root,
        ann_file='annotations/val_thermal.json',
        data_prefix=dict(img='images/val/visible/', img_ir='images/val/thermal/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_fusion_pipeline,
        return_classes=True,
        backend_args=backend_args)
DroneVehicle_f_val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val_thermal.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)
DroneVehicle_f_test_dataset=dict(
        type=dataset_type_fusion,
        data_root=data_root,
        ann_file='annotations/test_thermal.json',
        data_prefix=dict(
            img='images/test/visible/', img_ir='images/test/thermal/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_fusion_pipeline,
        return_classes=True,
        backend_args=backend_args)
DroneVehicle_f_test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/test_thermal.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)

# ============visdrone===========
data_root = 'data/VisDrone/'
metainfo = dict(
    classes = ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning tricycle", "bus", "motor")
)
visdrone_train_dataset=dict(
    type=dataset_type_train,
    data_root=data_root,
    ann_file='annotations/train.json',
    label_map_file='annotations/label_map.json',
    data_prefix=dict(img='images/train/'),
    filter_cfg=dict(filter_empty_gt=True),
    pipeline=train_visible_pipeline,
    return_classes=True,
    backend_args=backend_args)
visdrone_val_dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/VisDrone-DET_val_coco.json',
        data_prefix=dict(img='images/val/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_visible_pipeline,
        return_classes=True,
        backend_args=backend_args)
visdrone_val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/VisDrone-DET_val_coco.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)
visdrone_test_dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/VisDrone-DET_test_coco.json',
        data_prefix=dict(img='images/test/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_visible_pipeline,
        return_classes=True,
        backend_args=backend_args)
visdrone_test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/VisDrone-DET_test_coco.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)

# ===========Thermal DronePerson=============
data_root = 'data/RGBTDronePerson/'
metainfo = dict(
    classes = ('person', 'rider', 'crowd')
)
Person_train_dataset=dict(
    type='RepeatDataset',
    times=1,
    dataset = dict(
        type=dataset_type_train,
        data_root=data_root,
        ann_file='annotations/train.json',
        label_map_file='annotations/label_map.json',
        data_prefix=dict(img='images/train/thermal/'),
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_thermal_pipeline,
        return_classes=True,
        backend_args=backend_args))
Person_val_dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='images/val/thermal/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_thermal_pipeline,
        return_classes=True,
        backend_args=backend_args)
Person_val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)

# ===========RGBT DronePerson=============
data_root = 'data/RGBTDronePerson/'
Person_f_train_dataset=dict(
    type='RepeatDataset',
    times=1,
    dataset = dict(
        type=dataset_type_train_fusion,
        data_root=data_root,
        ann_file='annotations/train.json',
        label_map_file='annotations/label_map.json',
        data_prefix=dict(img='images/train/visible/', img_ir='images/train/thermal/'),
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_fusion_pipeline,
        return_classes=True,
        backend_args=backend_args))
Person_f_val_dataset=dict(
        type=dataset_type_fusion,
        data_root=data_root,
        ann_file='annotations/val.json',
        data_prefix=dict(img='images/val/visible/', img_ir='images/val/thermal/'),
        test_mode=True,
        metainfo=metainfo,
        pipeline=test_fusion_pipeline,
        return_classes=True,
        backend_args=backend_args)
Person_f_val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/val.json',
    metric='bbox',
    classwise=True,  # 开启类别级评估
    format_only=False,
    backend_args=backend_args)


dataset_prefixes = ['DroneVehicle_v', 'DroneVehicle_t', 'DroneVehicle_f', 'visdrone', 'DronePerson_t', 'DronePerson_f']

all_train_dataset = [DroneVehicle_v_train_dataset, DroneVehicle_t_train_dataset,
                     DroneVehicle_f_train_dataset, visdrone_train_dataset, Person_train_dataset, Person_f_train_dataset]
all_val_dataset = [DroneVehicle_v_val_dataset, DroneVehicle_t_val_dataset,
                   DroneVehicle_f_val_dataset, visdrone_val_dataset, Person_val_dataset, Person_f_val_dataset]
all_metrics = [DroneVehicle_v_val_evaluator, DroneVehicle_t_val_evaluator,
               DroneVehicle_f_val_evaluator, visdrone_val_evaluator, Person_val_evaluator, Person_f_val_evaluator]

all_test_dataset = [DroneVehicle_v_test_dataset, DroneVehicle_t_test_dataset,
                    DroneVehicle_f_test_dataset, visdrone_test_dataset, Person_val_dataset, Person_f_val_dataset]
all_test_metrics = [DroneVehicle_v_test_evaluator, DroneVehicle_t_test_evaluator,
                    DroneVehicle_f_test_evaluator, visdrone_test_evaluator, Person_val_evaluator, Person_f_val_evaluator]


train_dataloader = dict(
    batch_size=4,
    num_workers=8,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(type='ConcatDataset', datasets=all_train_dataset))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='ConcatDataset', datasets=all_val_dataset)) # add pipeline

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='ConcatDataset', datasets=all_test_dataset)) # add pipeline


val_evaluator = dict(
    type='MultiDatasetsEvaluator',
    metrics=all_metrics,
    dataset_prefixes=dataset_prefixes)
test_evaluator = dict(
    type='MultiDatasetsEvaluator',
    metrics=all_test_metrics,
    dataset_prefixes=dataset_prefixes)

