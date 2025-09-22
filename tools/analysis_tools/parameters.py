from mmengine.config import Config
from mmdet import models
from mmdet.registry import MODELS
import argparse
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from mmengine.config import Config, DictAction
from mmengine.logging import MMLogger
from mmengine.model import revert_sync_batchnorm
from mmengine.registry import init_default_scope
from mmengine.runner import Runner
from mmdet.registry import MODELS
try:
    from mmengine.analysis import get_model_complexity_info
    from mmengine.analysis.print_helper import _format_size
except ImportError:
    raise ImportError('Please upgrade mmengine >= 0.6.0')
# # 加载配置文件
# cfg = Config.fromfile(r'D:\Projects\DINO_mmdet3\mmdetection\configs\faster_rcnn\freq_faster-rcnn_r50_fpn_1x_pixray.py')
def parse_args():
    parser = argparse.ArgumentParser(description='Get a detector flops')
    # parser.add_argument('config', help='train config file path')
    # dino r50 320,320 keep redio= false Flops: 26.891G Params: 58.376M
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\dino-4scale_r50_8xb2-12e_pixray_mine68.py', help='train config file path')

    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\dino-5scale_swin-l_8xb2-12e_coco_mine68.py', help='train config file path')

    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\deformable_detr\deformable-detr_r50_16xb2-50e_pixray.py', help='train config file path')

    # todo 测试flops的时候需要令pixray_detection.py中的keep radio=False, 测完还得改回来
    # freq dino r50 73.557M 26.82G 一层
    parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\Fre_DINO_r50_pixray.py', help='train config file path')

    # freq dino swinl
    # parser.add_argument('--config',default=r'E:\D2E\Projects\DINO_mmdet3\checkpoint\Fre_DINO\swinl_pixray\dinoswin128v2\Fre_DINO_swin-l_pixray.py', help='train config file path')

    parser.add_argument(
        '--num-images',
        type=int,
        default=100,
        help='num images of calculate model flops')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    args = parser.parse_args()
    return args
args = parse_args()
cfg = Config.fromfile(args.config)
# 使用 MODELS.build() 构建模型
model = MODELS.build(cfg.model)

# 将模型切换为评估模式
model.eval()

# 输入假数据进行推理（例如：batch_size=1，输入尺寸为224x224）
import torch
input_tensor = torch.randn(1, 3, 320, 320)

# 计算模型的复杂度（参数和FLOPs）
from torchstat import stat
stat(model, input_tensor)
