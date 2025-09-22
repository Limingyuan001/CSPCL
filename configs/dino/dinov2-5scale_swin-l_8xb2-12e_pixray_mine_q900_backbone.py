_base_ = './dino-5scale_swin-l_8xb2-12e_pixray_mine_q900.py'
# -------------------------------------------------#
# 记录一下更改内容
# 第一，改上面的数据集
# 第二，将frozen_block=1注释掉
# 第三，RandomChoiceResize中的图片比例不符合320*320，需要更改
# 第四，类别数从80-->15
# 第五，由于只有一张显卡，所以auto_scale_lr的batch_size=2 在上层文件中./pixray_mine，需要和configs/_base_/datasets/pixray_detection.py中的batchsize一起改
# 第六，改为加载全部预训练模型load_from
# 后续可能需要更改学习率，num_workers,num_queries,以及多少轮测试与保存等
# -------------------------------------------------#
fp16 = dict(loss_scale=512.)
# pretrained = 'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window12_384_22k.pth'  # noqa
# num_levels = 5
model = dict(
    type='DINO',# 影响mmdet/models/detectors/__init__.py
    num_queries=30,  # num_matching_queries 900
    backbone=dict(
        init_cfg=dict(type='Pretrained',
                      checkpoint=r'https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_large_patch4_window12_384_22k.pth')
    ),
    decoder=dict(
        num_layers=6,
        return_intermediate=True,
        layer_cfg=dict(
            self_attn_cfg=dict(embed_dims=256, num_heads=8,
                               dropout=0.0,
                               ),  # 0.1 for DeformDETR TODO 注意这里是否启用要看后面的flag_cfg：当self_attn_flag==False的时候不进行调用
            ffn0_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0,
            ),  # TODO 来自于DeformableDetrTransformerDecoderLayer的 self.ffn0 = FFN(**self.ffn0_cfg)，目前不清楚使用了什么初始化方法;需要再DetrTransformerDecoderLayer的init中加入ffn0_cfg:OptConfigType = dict(...)
            cross_attn_cfg=dict(embed_dims=256, num_levels=5,
                                dropout=0.0),  # 0.1 for DeformDETR
            ffn_cfg=dict(
                embed_dims=256,
                feedforward_channels=2048,  # 1024 for DeformDETR
                ffn_drop=0.0),
            # flag_cfg=dict(self_attn_flag=True,
            #                 ffn0_flag=True,
            #                 decoder_cross_attn_flag = False,
            #                 decoder_deform_attn_flag = True
            #               )# TODO 注意这行存在的话就代表是用ffn0，否则使用self-attn
        ),  # 0.1 for DeformDETR
        post_norm_cfg=None),
    bbox_head=dict(
        type='DINOHead',
        num_classes=15, # 改成了15类
        sync_cls_avg_factor=True,
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=1.0),  # 2.0 in DeformDETR
        loss_bbox=dict(type='L1Loss', loss_weight=5.0),
        loss_iou=dict(type='GIoULoss', loss_weight=2.0)),

    # test_cfg=dict(max_per_img=300),
    test_cfg=dict(max_per_img=300),
# init_cfg=dict(type='Pretrained', checkpoint= r'E:\D2E\Projects\DINO_mmdet3\pretrained_model/swin_large_patch4_window12_384_22k.pth')

    # num_queries=900,  # num_matching_queries 900
    # num_feature_levels=num_levels,
    # backbone=dict(
    #     _delete_=True,
    #     type='SwinTransformer',
    #     pretrain_img_size=384,
    #     embed_dims=192,
    #     depths=[2, 2, 18, 2],
    #     num_heads=[6, 12, 24, 48],
    #     window_size=12,
    #     mlp_ratio=4,
    #     qkv_bias=True,
    #     qk_scale=None,
    #     drop_rate=0.,
    #     attn_drop_rate=0.,
    #     drop_path_rate=0.2,
    #     patch_norm=True,
    #     out_indices=(0, 1, 2, 3),
    #     # Please only add indices that would be used
    #     # in FPN, otherwise some parameter will not be used
    #     with_cp=True,
    #     convert_weights=True,
    #     # init_cfg=dict(type='Pretrained', checkpoint=pretrained)
    # ),
    # neck=dict(in_channels=[192, 384, 768, 1536], num_outs=num_levels),
    # encoder=dict(layer_cfg=dict(self_attn_cfg=dict(num_levels=num_levels))),
    # decoder=dict(layer_cfg=dict(cross_attn_cfg=dict(num_levels=num_levels)))
)
# optimizer
max_epochs = 12
# learning policy
# max_epochs = 12
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1) #
# TODO 重新设计了学习率上升和下降的策略
param_scheduler = [
    # dict(
    #     type='LinearLR',  # 使用线性学习率预热
    #     start_factor=0.001, # 学习率预热的系数
    #     by_epoch=False,  # 按 iteration 更新预热学习率
    #     begin=0,  # 从第一个 iteration 开始
    #     end=500),  # 到第 500 个 iteration 结束
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        # milestones=[max_epochs*11//12],  ## 在哪几个 epoch 进行学习率衰减,TODO 这个地方原本是11，训练多轮需要改一下 max_epochs*11//12
        milestones=[max_epochs * 11 // 12],

        gamma=0.1)# 学习率衰减系数
]
 # TODO 保留最佳模型和最新的模型
default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        max_keep_ckpts=1,
        save_best='auto'))
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        # lr=0.0001,#lr=0.0001,  # 0.0002 for DeformDETR
        lr=1e-4,  # lr=0.0001,  # 0.0002 for DeformDETR

        weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)})

)  # custom_keys contains sampling_offsets and reference_points in DeformDETR  # noqa
# load_from = 'E:\D2E\Projects\DINO_mmdet3\pretrained_model\dino-5scale_swin-l_8xb2-12e_coco_20230228_072924-a654145f.pth'

# TODO 这里路径索引不明白了，不知道为啥不对研究一下