# Copyright (c) OpenMMLab. All rights reserved.
from .activations import SiLU
from .bbox_nms import fast_nms, multiclass_nms
from .brick_wrappers import AdaptiveAvgPool2d, adaptive_avg_pool2d
from .conv_upsample import ConvUpsample
from .csp_layer import CSPLayer
from .dropblock import DropBlock
from .ema import ExpMomentumEMA
from .inverted_residual import InvertedResidual
from .matrix_nms import mask_matrix_nms
from .msdeformattn_pixel_decoder import MSDeformAttnPixelDecoder
from .normed_predictor import NormedConv2d, NormedLinear
from .pixel_decoder import PixelDecoder, TransformerEncoderPixelDecoder
from .positional_encoding import (LearnedPositionalEncoding,
                                  SinePositionalEncoding,
                                  SinePositionalEncoding3D)
from .res_layer import ResLayer, SimplifiedBasicBlock
from .se_layer import ChannelAttention, DyReLU, SELayer
# yapf: disable
from .transformer import (MLP, AdaptivePadding, CdnQueryGenerator,
                          ConditionalAttention,
                          ConditionalDetrTransformerDecoder,
                          ConditionalDetrTransformerDecoderLayer,
                          DABDetrTransformerDecoder,
                          DABDetrTransformerDecoderLayer,
                          DABDetrTransformerEncoder,
                          DeformableDetrTransformerDecoder,
                          DeformableDetrTransformerDecoderLayer,
                          DeformableDetrTransformerEncoder,
                          DeformableDetrTransformerEncoderLayer,
                          DetrTransformerDecoder, DetrTransformerDecoderLayer,
                          DetrTransformerEncoder, DetrTransformerEncoderLayer,
                          DinoTransformerDecoder, DynamicConv,
                          Mask2FormerTransformerDecoder,
                          Mask2FormerTransformerDecoderLayer,
                          Mask2FormerTransformerEncoder, PatchEmbed,
                          PatchMerging, coordinate_to_encoding,
                          inverse_sigmoid, nchw_to_nlc, nlc_to_nchw,
                          CdnQueryGeneratorv2,CdnQueryGeneratorv2HaveEmbedding,
                          CdnQueryGeneratorv2LowerLeftCorner,
                          CdnQueryGeneratorv2UpperRightCorner,
                            CdnQueryGeneratorv2ALL0


                          )

# yapf: enable
# from .transformer.FSEL_modules_original import ETB
# from .transformer.FSEL_modules_original import ETBv1 as ETB  # 7 未验证
# from .transformer.FSEL_modules_original import ETBv2 as ETB  # 11
# from .transformer.FSEL_modules_original import ETBv3 as ETB  # 12
# from .transformer.FSEL_modules_original import ETBv4 as ETB  # 13-24
# from .transformer.FSEL_modules_original import ETBv5 as ETB  # 25-32
from .transformer.FSEL_modules_original import ETBv6 as ETB  # 33-
from .Gaussion_kernel_filter import apply_gaussian_filter_pytorch
from .Gaussion_kernel_filter import apply_gaussian_filter_to_image  # 去除黑边的版本
from .Gaussion_kernel_filter import apply_gaussian_filter_to_image_cv2  # cv2版本
from .Gaussion_kernel_filter import apply_medianBlur_filter_to_image_cv2  # cv2版本中值滤波

from .Gaussion_kernel_filter import apply_gaussian_filter_to_image_cv2_orginal_image  # cv2版本 应用在原始图像而不是特征上，不需要for循环考虑多尺度特征的处理

from .Gaussion_kernel_filter import add_gaussian_noise
from .Gaussion_kernel_filter import downsample_and_expand
__all__ = [
    'fast_nms', 'multiclass_nms', 'mask_matrix_nms', 'DropBlock',
    'PixelDecoder', 'TransformerEncoderPixelDecoder',
    'MSDeformAttnPixelDecoder', 'ResLayer', 'PatchMerging',
    'SinePositionalEncoding', 'LearnedPositionalEncoding', 'DynamicConv',
    'SimplifiedBasicBlock', 'NormedLinear', 'NormedConv2d', 'InvertedResidual',
    'SELayer', 'ConvUpsample', 'CSPLayer', 'adaptive_avg_pool2d',
    'AdaptiveAvgPool2d', 'PatchEmbed', 'nchw_to_nlc', 'nlc_to_nchw', 'DyReLU',
    'ExpMomentumEMA', 'inverse_sigmoid', 'ChannelAttention', 'SiLU', 'MLP',
    'DetrTransformerEncoderLayer', 'DetrTransformerDecoderLayer',
    'DetrTransformerEncoder', 'DetrTransformerDecoder',
    'DeformableDetrTransformerEncoder', 'DeformableDetrTransformerDecoder',
    'DeformableDetrTransformerEncoderLayer',
    'DeformableDetrTransformerDecoderLayer', 'AdaptivePadding',
    'coordinate_to_encoding', 'ConditionalAttention',
    'DABDetrTransformerDecoderLayer', 'DABDetrTransformerDecoder',
    'DABDetrTransformerEncoder', 'ConditionalDetrTransformerDecoder',
    'ConditionalDetrTransformerDecoderLayer', 'DinoTransformerDecoder',
    'CdnQueryGenerator', 'Mask2FormerTransformerEncoder',
    'Mask2FormerTransformerDecoderLayer', 'Mask2FormerTransformerDecoder',
    'SinePositionalEncoding3D',
    'CdnQueryGeneratorv2','CdnQueryGeneratorv2HaveEmbedding',
    'CdnQueryGeneratorv2LowerLeftCorner','CdnQueryGeneratorv2UpperRightCorner',
    'CdnQueryGeneratorv2ALL0',
    'add_gaussian_noise',
    'downsample_and_expand'
]
