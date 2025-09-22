# Copyright (c) OpenMMLab. All rights reserved.
from .atss import ATSS
from .autoassign import AutoAssign
from .base import BaseDetector
# done 不同于from .dinov2_2 import DINOv2
#  由于mmdet/models/detectors/detr.py是一个比较基础的父类，会被/detectors/detr.py和deformable_detr.py中调用，
#  其形式为from .base_detr_tmp import DetectionTransformer，
#  所以只在这里from .base_detr_tmp 改成from .base_detr import DetectionTransformer的话会
#  导致此处的DetectionTransformer和detr.py还有deformable_detr.py中的DetectionTransformer不一致，报错为重复注册

#  done 注意！！重命名base_detr为base_detr_FOAM这类会导致所有三处import跟着改变，所以通过折腾文件名的方法最后还是在import原始的FOAM或者基础方法
#------------------------------------------------#
# 2025/5/13更新 FAOM的使用方法，通过调整三个文件，mmdet/models/detectors/__init__.py；
# mmdet/models/detectors/detr.py；mmdet/models/detectors/deformable_detr.py中的内容
# from .base_detr import DetectionTransformer改成为from .base_detr_FOAM import DetectionTransformer
#------------------------------------------------#

from .base_detr import DetectionTransformer  # done 原始版的，改用这个就能屏蔽FOAM了不要直接修改名字，否则会导致重构
# from .base_detr_FOAM import DetectionTransformer  # done 启用FOAM第1/3处 2025/5/13

## from .base_detr_tmp import DetectionTransformer  # done 2025/5/13 这个是含FOAM的版本，基本面没啥用了，但是现别删，
## from .base_detr_FSTB_NoAlign import DetectionTransformer
## from .base_detr_FOAM import DetectionTransformer # done 启用FOAM 2025/3/25 直接复制原来含有FOAM的base_detr文件，并且把base_detr保留

from .boxinst import BoxInst
from .cascade_rcnn import CascadeRCNN
from .centernet import CenterNet
from .condinst import CondInst
from .conditional_detr import ConditionalDETR
from .cornernet import CornerNet
from .crowddet import CrowdDet
from .d2_wrapper import Detectron2Wrapper
from .dab_detr import DABDETR
from .ddod import DDOD
from .deformable_detr import DeformableDETR
from .detr import DETR

from .fast_rcnn import FastRCNN
from .faster_rcnn import FasterRCNN
from .fcos import FCOS
from .fovea import FOVEA
from .fsaf import FSAF
from .gfl import GFL
from .glip import GLIP
from .grid_rcnn import GridRCNN
from .htc import HybridTaskCascade
from .kd_one_stage import KnowledgeDistillationSingleStageDetector
from .lad import LAD
from .mask2former import Mask2Former
from .mask_rcnn import MaskRCNN
from .mask_scoring_rcnn import MaskScoringRCNN
from .maskformer import MaskFormer
from .nasfcos import NASFCOS
from .paa import PAA
from .panoptic_fpn import PanopticFPN
from .panoptic_two_stage_segmentor import TwoStagePanopticSegmentor
from .point_rend import PointRend
from .queryinst import QueryInst
from .reppoints_detector import RepPointsDetector
from .retinanet import RetinaNet
from .rpn import RPN
from .rtmdet import RTMDet
from .scnet import SCNet
from .semi_base import SemiBaseDetector
from .single_stage import SingleStageDetector
from .soft_teacher import SoftTeacher
from .solo import SOLO
from .solov2 import SOLOv2
from .sparse_rcnn import SparseRCNN
from .tood import TOOD
from .trident_faster_rcnn import TridentFasterRCNN
from .two_stage import TwoStageDetector
from .vfnet import VFNet
from .yolact import YOLACT
from .yolo import YOLOV3
from .yolof import YOLOF
from .yolox import YOLOX

from .dino import DINO
# from .dino_8 import DINO
# from .dino_10 import DINO

# from .dinov2 import DINOv2
# from .dinov2_1 import DINOv2
from .dinov2_2 import DINOv2
# from .dinov2_3 import DINOv2
# from .dinov2_4 import DINOv2
# from .dinov2_5 import DINOv2
# from .dinov2_6 import DINOv2
# from .dinov2_7 import DINOv2
# from .dinov2_8 import DINOv2
# from .dinov2_9 import DINOv2



from .faster_rcnn_freq import FasterRCNN_freq  # 2024/12/19 测试freq方法的通用性
from .cascade_rcnn_freq import CascadeRCNN_freq  # 2024/12/20 测试freq方法的通用性
from .maskformer_freq import MaskFormer_freq  # 2025/3/14 测试freq方法在分割方法的通用性
from .mask_rcnn_freq import MaskRCNN_freq  # 2025/3/15 测试freq方法在分割方法的通用性
from .condinst_freq import CondInst_freq
__all__ = [
    'ATSS', 'BaseDetector', 'SingleStageDetector', 'TwoStageDetector', 'RPN',
    'KnowledgeDistillationSingleStageDetector', 'FastRCNN', 'FasterRCNN',
    'MaskRCNN', 'CascadeRCNN', 'HybridTaskCascade', 'RetinaNet', 'FCOS',
    'GridRCNN', 'MaskScoringRCNN', 'RepPointsDetector', 'FOVEA', 'FSAF',
    'NASFCOS', 'PointRend', 'GFL', 'CornerNet', 'PAA', 'YOLOV3', 'YOLACT',
    'VFNet', 'DETR', 'TridentFasterRCNN', 'SparseRCNN', 'SCNet', 'SOLO',
    'SOLOv2', 'DeformableDETR', 'AutoAssign', 'YOLOF', 'CenterNet', 'YOLOX',
    'TwoStagePanopticSegmentor', 'PanopticFPN', 'QueryInst', 'LAD', 'TOOD',
    'MaskFormer', 'DDOD', 'Mask2Former', 'SemiBaseDetector', 'SoftTeacher',
    'RTMDet', 'Detectron2Wrapper', 'CrowdDet', 'CondInst', 'BoxInst',
    'DetectionTransformer', 'ConditionalDETR', 'DINO', 'DABDETR', 'GLIP',
    'DINOv2', 'FasterRCNN_freq', 'CascadeRCNN_freq',"MaskFormer_freq",
    'MaskRCNN_freq', 'CondInst_freq'
]
