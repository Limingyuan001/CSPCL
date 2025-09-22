_base_ = [
    '../_base_/datasets/pixray_instance.py',
    '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py'
]

# model settings
model = dict(
    type='SOLOv2',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_mask=True,
        pad_size_divisor=32),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        # frozen_stages=1,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50'),
        style='pytorch'),
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=0,
        num_outs=5),
    mask_head=dict(
        type='SOLOV2Head',
        num_classes=15,
        in_channels=256,
        feat_channels=512,
        stacked_convs=4,
        strides=[8, 8, 16, 32, 32],
        scale_ranges=((1, 96), (48, 192), (96, 384), (192, 768), (384, 2048)),
        pos_scale=0.2,
        num_grids=[40, 36, 24, 16, 12],
        cls_down_index=0,
        mask_feature_head=dict(
            feat_channels=128,
            start_level=0,
            end_level=3,
            out_channels=256,
            mask_stride=4,
            norm_cfg=dict(type='GN', num_groups=32, requires_grad=True)),
        loss_mask=dict(type='DiceLoss', use_sigmoid=True, loss_weight=3.0),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0)),
    # model training and testing settings
    test_cfg=dict(
        nms_pre=500,
        score_thr=0.1,
        mask_thr=0.5,
        filter_thr=0.05,
        kernel='gaussian',  # gaussian/linear
        sigma=2.0,
        max_per_img=100))

# optimizer
optim_wrapper = dict(
    optimizer=dict(lr=0.01), clip_grad=dict(max_norm=35, norm_type=2))

# val_evaluator = dict(metric='segm')
# test_evaluator = val_evaluator
 # TODO 保留最佳模型和最新的模型
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        max_keep_ckpts=1,
        save_best='auto'))
# dataset settings
# done 不知道为啥，这段话直接变成pixray_instance_only.py就不行，就得没结果。就得引用pixray_instance.py 再这样效果最好
dataset_type = 'CocoDataset'
data_root = 'D:\Projects\data\PIXray_coco/'  # 'D:\Projects\data\PIXray_coco/'
# TODO mmdetection 3.0后config无法影响数据集类别内容了，直接在D:\Projects\DINO_mmdet3\mmdetection\mmdet\datasets\voc.py中改
# metainfo = {
#     'classes': ('Gun', 'Knife', 'Lighter', 'Battery', 'Pliers', 'Scissors', 'Wrench', 'Hammer', 'Screwdriver', 'Dart', 'Bat', 'Fireworks', 'Saw_blade',
#            'Razor_blade', 'Pressure_vessel'),
#     'palette': [
#         (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
#         (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
#         (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0),
#         (175, 116, 175), (250, 0, 30), (165, 42, 42)
#     ]
# }
# Example to use different file client
# Method 1: simply set the data root and let the file I/O module
# automatically infer from prefix (not support LMDB and Memcache yet)

# data_root = 's3://openmmlab/datasets/detection/coco/'

# Method 2: Use `backend_args`, `file_client_args` in versions before 3.0.0rc6
# backend_args = dict(
#     backend='petrel',
#     path_mapping=dict({
#         './data/': 's3://openmmlab/datasets/detection/',
#         'data/': 's3://openmmlab/datasets/detection/'
#     }))
backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    # dict(type='LoadAnnotations', with_bbox=True),
    # dict(type='LoadAnnotations', with_bbox=True, with_mask=True),  # todo 这句话特别重要，没他无法加载segmentation标签
    dict(type='LoadAnnotations', with_mask=True),  # todo 这句话特别重要，没他无法加载segmentation标签
    dict(type='Resize', scale=(320, 320), keep_ratio=True),
    # dict(type='Resize', scale=(320, 320), keep_ratio=False),# TODO 为了测试flops才取消keep ratio
    # dict(type='Resize', scale=(1330, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    # dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-5, 1e-5), by_mask=True),  # todo 不确定干啥的，反正跟mask有关系，保留
    dict(type='FilterAnnotations', by_mask=True),  # todo 不确定干啥的，反正跟mask有关系，保留
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(320, 320), keep_ratio=True),
    # dict(type='Resize', scale=(320, 320), keep_ratio=False), # TODO 为了测试flops才取消keep ratio
    # dict(type='Resize', scale=(1330, 800), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    # dict(type='LoadAnnotations', with_bbox=True),
    # dict(type='LoadAnnotations', with_bbox=True, with_mask=True),  # todo 这句话特别重要，没他无法加载segmentation标签
    dict(type='LoadAnnotations', with_mask=True),  # todo 这句话特别重要，没他无法加载segmentation标签

    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/pixray_train.json',
        data_prefix=dict(img='train/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args))
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/pixray_test.json',
        data_prefix=dict(img='test/'),
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))
test_dataloader = val_dataloader
# test_dataloader = dict(# TODO 本来想直接test和val呢感觉这里啥用了，本来后面就有注释推理的结果可能需要单独进行map计算啥的
#     batch_size=1,
#     num_workers=2,
#     persistent_workers=True,
#     drop_last=False,
#     sampler=dict(type='DefaultSampler', shuffle=False),
#     dataset=dict(
#         type=dataset_type,
#         data_root=data_root,
#         ann_file='annotations/instances_train2017.json',
#         data_prefix=dict(img='train2017/'),
#         test_mode=True,
#         pipeline=test_pipeline,
#         backend_args=backend_args))

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/pixray_test.json',
    # metric='bbox',
    # metric=['bbox', 'segm'],
    metric=['segm'],
    format_only=False,
    backend_args=backend_args)
test_evaluator = val_evaluator