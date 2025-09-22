_base_ = [
    '../_base_/datasets/RSNA_pneumonia_detection.py', '../_base_/default_runtime.py'
]
# -------------------------------------------------#
# 记录一下更改内容
# 第一，改上面的数据集
# 第二，将frozen_block=1注释掉
# 第三，RandomChoiceResize中的图片比例不符合320*320，需要更改
# 第四，类别数从80-->15
# 第五，由于只有一张显卡，所以auto_scale_lr的batch_size=2
# 第六，改为加载全部预训练模型load_from
# 后续可能需要更改学习率，num_workers,num_queries,以及多少轮测试与保存等
# -------------------------------------------------#
# todo 原本只需要在dino上调用headv3使用dinov3head4.py
# ao-detr 需要使用DINOv2 r50 +dinov2-2 + head6 30 QFL+LFN6average（.dinov2_six_layers_average）
# todo 如果想在AO-detr上加对比学习的话需要在config里改dinov2；loss改成QFL；
#  此外还需要将transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
train_batch_size=2
model = dict(
    type='DINO',
    num_queries=30,  # num_matching_queries 900
    with_box_refine=True,
    as_two_stage=True,
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=1),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(1, 2, 3),
        # frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=False),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')
    ),
    neck=dict(
        type='ChannelMapper',
        in_channels=[512, 1024, 2048],
        kernel_size=1,
        out_channels=256,
        act_cfg=None,
        norm_cfg=dict(type='GN', num_groups=32),
        num_outs=4),
    encoder=dict(
        num_layers=6,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_levels=4,
                               dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0),
            flag_cfg = dict(
                self_attn_flag=True,
                ETB_attn_flag=False,
                ffn0_flag=False,
                decoder_cross_attn_flag=False,
                decoder_deform_attn_flag=True
            )  # TODO 通过flag来更改detr_layers.py encoder的self-attn的版本
        )),  # 0.1 for DeformDETR
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_heads=8,
                               dropout=0.0),  # 0.1 for DeformDETR
            cross_attn_cfg=dict(embed_dims=256, num_levels=4,
                                dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0)
            ,
            flag_cfg = dict(
                    self_attn_flag=True,
                    ETB_attn_flag=False,
                    ffn0_flag=False,
                    decoder_cross_attn_flag=False,
                    decoder_deform_attn_flag=True
                    ) # TODO 通过flag来更改detr_layers.py decoder的self-attn的版本
        ),  # 0.1 for DeformDETR
        post_norm_cfg=None),
    positional_encoding=dict(
        num_feats=128,
        normalize=True,
        offset=0.0,  # -0.5 for DeformDETR
        temperature=20),  # 10000 for DeformDETR
    bbox_head=dict(
        type='DINOHead',
        # type='DINOHeadv2',
        # type='DINOHeadv3',
        num_classes=2,  # 改成了1类
        sync_cls_avg_factor=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),  # 2.0 in DeformDETR
        # loss_cls=dict(
        #     type='QualityFocalLoss',
        #     use_sigmoid=True,
        #     beta=2.0,
        #     loss_weight=1.0),
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0)),
    dn_cfg=dict(  # TODO: Move to model.train_cfg ?
        label_noise_scale=0.5,
        box_noise_scale=1.0,  # 0.4 for DN-DETR
        group_cfg=dict(dynamic=True, num_groups=None,
                       num_dn_queries=100)),  # TODO: half num_dn_queries
    # training and testing settings
    train_cfg=dict(
        assigner=dict(
            type='HungarianAssigner',
            match_costs=[
                dict(type='FocalLossCost', weight=2.0),
                dict(type='BBoxL1Cost', weight=5.0, box_format='xywh'),
                dict(type='IoUCost', iou_mode='giou', weight=2.0)
            ])),
    # test_cfg=dict(max_per_img=300))  # 100 for DeformDETR
test_cfg = dict(max_per_img=5))  # 100 for DeformDETR

# train_pipeline, NOTE the img_scale and the Pad's size_divisor is different
# from the default setting in mmdet.
train_pipeline = [
    dict(type='LoadImageFromFile', backend_args={{_base_.backend_args}}),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    # scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                    #         (608, 1333), (640, 1333), (672, 1333), (704, 1333),
#                     #         (736, 1333), (768, 1333), (800, 1333)],
scales=[(192, 320), (205, 320), (218, 320), (230, 320),
                            (243, 320), (256, 320), (269, 320), (282, 320),
                            (294, 320), (307, 320), (320, 320)],
# scales=[(96, 160), (102, 160), (109, 160), (115, 160),
#  (121, 160), (128, 160), (134, 160), (141, 160),
#  (147, 160), (153, 160), (160, 160)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    # The radio of all image in train dataset < 7
                    # follow the original implement
                    # scales=[(400, 4200), (500, 4200), (600, 4200)],
                    scales=[(160, 1008), (200, 1008), (240, 1008)],
                    # scales=[(80, 504), (100, 504), (120, 504)],


                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    # crop_size=(384, 600),
                    crop_size=(150, 200),  # 320/800*384 , 600/1333*320
                    # crop_size=(75, 100),  #


                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    # scales=[(480, 1333), (512, 1333), (544, 1333), (576, 1333),
                    #         (608, 1333), (640, 1333), (672, 1333), (704, 1333),
                    #         (736, 1333), (768, 1333), (800, 1333)],
scales=[(192, 320), (205, 320), (218, 320), (230, 320),
                            (243, 320), (256, 320), (269, 320), (282, 320),
                            (294, 320), (307, 320), (320, 320)],
# scales=[(96, 160), (102, 160), (109, 160), (115, 160),
#  (121, 160), (128, 160), (134, 160), (141, 160),
#  (147, 160), (153, 160), (160, 160)],
                    keep_ratio=True)
            ]
        ]),
    dict(type='PackDetInputs')
]
# train_pipeline = [
#     dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
#     dict(type='LoadAnnotations', with_bbox=True),
#     dict(type='Resize', scale=(64, 64), keep_ratio=True),
#     # dict(type='Resize', scale=(320, 320), keep_ratio=False),# TODO 为了测试flops才取消keep ratio
#     # dict(type='Resize', scale=(1330, 800), keep_ratio=True),
#     dict(type='RandomFlip', prob=0.5),
#     dict(type='PackDetInputs')
# ]
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=_base_.backend_args),
    # dict(type='Resize', scale=(64, 64), keep_ratio=True),  # todo 研究能不能通过缩小图片尺寸来搞到AP_s
    # dict(type='Resize', scale=(160, 160), keep_ratio=True), # todo 研究能不能通过缩小图片尺寸来搞到AP_s
    dict(type='Resize', scale=(320, 320), keep_ratio=True),  #
    # dict(type='Resize', scale=(320, 320), keep_ratio=False), # TODO 为了测试flops才取消keep ratio
    # dict(type='Resize', scale=(1330, 800), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
train_dataloader = dict(
    batch_size=train_batch_size,
    dataset=dict(
        filter_cfg=dict(filter_empty_gt=False), pipeline=train_pipeline))

# optimizer
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.0001,  # 0.0002 for DeformDETR
        weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)})
)  # custom_keys contains sampling_offsets and reference_points in DeformDETR  # noqa

# learning policy
max_epochs = 12
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1)

val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        # milestones=[11],
        milestones=[8],
        gamma=0.1)
]
 # TODO 保留最佳模型和最新的模型
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        max_keep_ckpts=1,
        save_best='auto'))
# NOTE: `auto_scale_lr` is for automatically scaling LR,
# USER SHOULD NOT CHANGE ITS VALUES.
# base_batch_size = (8 GPUs) x (2 samples per GPU)
auto_scale_lr = dict(base_batch_size=train_batch_size)
# load_from = 'E:\D2E\Projects\DINO_mmdet3\pretrained_model\dino-4scale_r50_8xb2-12e_coco_20221202_182705-55b2bba2.pth'