_base_ = './freq_mask-rcnn_r50_fpn_1x_pixray_instance.py'
model = dict(
    backbone=dict(
        depth=101,
        init_cfg=dict(type='Pretrained',
                      checkpoint='torchvision://resnet101')))
