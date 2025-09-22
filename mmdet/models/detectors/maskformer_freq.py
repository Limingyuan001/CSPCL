# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Tuple

from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from .single_stage import SingleStageDetector
from ..layers import ETB
from ..layers import apply_gaussian_filter_pytorch
from ..layers import apply_gaussian_filter_to_image  # 去除黑边的版本
from ..layers import apply_gaussian_filter_to_image_cv2  # cv2版本
from ..layers import apply_medianBlur_filter_to_image_cv2  # cv2版本中值滤波
from ..layers import apply_gaussian_filter_to_image_cv2_orginal_image  # cv2版本 应用在原始图像而不是特征上，不需要for循环考虑多尺度特征的处理
import torch.nn.functional as F

@MODELS.register_module()
class MaskFormer_freq(SingleStageDetector):
    r"""Implementation of `Per-Pixel Classification is
    NOT All You Need for Semantic Segmentation
    <https://arxiv.org/pdf/2107.06278>`_."""

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 panoptic_head: OptConfigType = None,
                 panoptic_fusion_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None
                 , cam=False  # TODO 添加一个是否可视化的判断
                 , visualization_sampling_point=False  # TODO 添加一个是否可视化采样点的判断
                 ):
        super(SingleStageDetector, self).__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.cam = cam
        self.visualization_sampling_point = visualization_sampling_point
        self.backbone = MODELS.build(backbone)
        if neck is not None:
            self.neck = MODELS.build(neck)

        panoptic_head_ = panoptic_head.deepcopy()
        panoptic_head_.update(train_cfg=train_cfg)
        panoptic_head_.update(test_cfg=test_cfg)
        self.panoptic_head = MODELS.build(panoptic_head_)

        panoptic_fusion_head_ = panoptic_fusion_head.deepcopy()
        panoptic_fusion_head_.update(test_cfg=test_cfg)
        self.panoptic_fusion_head = MODELS.build(panoptic_fusion_head_)

        self.num_things_classes = self.panoptic_head.num_things_classes
        self.num_stuff_classes = self.panoptic_head.num_stuff_classes
        self.num_classes = self.panoptic_head.num_classes

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        # self.ETB = ETB(self.panoptic_head.decoder_embed_dims, self.panoptic_head.decoder_embed_dims)
        self.ETB = ETB(self.panoptic_head.decoder_embed_dims*8, self.panoptic_head.decoder_embed_dims*8)
        self.ETB1024 = ETB(self.panoptic_head.decoder_embed_dims*4, self.panoptic_head.decoder_embed_dims*4)

    # def loss(self, batch_inputs: Tensor,
    #          batch_data_samples: SampleList) -> Dict[str, Tensor]:
    #     """
    #     Args:
    #         batch_inputs (Tensor): Input images of shape (N, C, H, W).
    #             These should usually be mean centered and std scaled.
    #         batch_data_samples (list[:obj:`DetDataSample`]): The batch
    #             data samples. It usually includes information such
    #             as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
    #
    #     Returns:
    #         dict[str, Tensor]: a dictionary of loss components
    #     """
    #     x = self.extract_feat(batch_inputs)
    #     losses = self.panoptic_head.loss(x, batch_data_samples)
    #     return losses

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Dict[str, Tensor]:
        """
        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        # x = self.extract_feat(batch_inputs)
        img_feats = self.extract_feat(batch_inputs)

        # todo 尝试直接对图像进行高斯滤波，因为只有原始信息的破坏才能保证是真的模糊了边缘和纹理2024/12/16
        batch_inputs_gb = apply_gaussian_filter_to_image_cv2_orginal_image(batch_inputs, kernel_size=3,
                                                                           sigma=5)  # 制造模糊边缘的图像
        img_feats_gb = self.backbone(batch_inputs_gb)  # 提取模糊图像的特征

        # 使用ETB处理img_feats_gb得到img_feats_gb_sharp的估计值，备用，用来和真正的img_feats进行对比
        # img_feats_gb_sharp = tuple(self.ETB(feat) for feat in img_feats_gb)
        img_feats_gb_sharp = img_feats_gb
        # 只对256通道ETB 2024/12/19
        # img_feats_gb_sharp[0] = self.ETB(img_feats_gb[0])
        # 第1步: 将元组转换为列表
        img_feats_gb_sharp_list = list(img_feats_gb_sharp)
        # 第2步: 在列表中进行修改
        # img_feats_gb_sharp_list[0] = self.ETB(img_feats_gb[0])  # 修改操作
        # img_feats_gb_sharp_list[1] = self.ETB512(img_feats_gb[1])  # 修改操作

        img_feats_gb_sharp_list[-1] = self.ETB(img_feats_gb[-1])  # 修改操作 233 234 done 应该用深层特征试试，以前faster都弄得浅层，与detr系列不一致
        # img_feats_gb_sharp_list[-2] = self.ETB1024(img_feats_gb[-2])  # 修改操作 234 done 应该用深层特征试试，以前faster都弄得浅层，与detr系列不一致

        # 第3步: 将列表转换回元组
        img_feats_gb_sharp = tuple(img_feats_gb_sharp_list)

        # KL_loss = 0
        MSE_loss = 0
        # for feat, sharp_feat in zip(img_feats[:], img_feats_gb_sharp[:]):  # 48 51 70 85 95 100
        # for feat, sharp_feat in zip(img_feats[-1:], img_feats_gb_sharp[-1:]):  # 49 55 59 62 63 82 96 101 108
        # for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # 50 97
        # for feat, sharp_feat in zip(img_feats[-2:-1], img_feats_gb_sharp[-2:-1]):  # 52 60 84 98 104
        # for feat, sharp_feat in zip(img_feats[-2:], img_feats_gb_sharp[-2:]):  # 61 83 99 102 106 107
        # for feat, sharp_feat in zip(img_feats[-3:], img_feats_gb_sharp[-3:]):  # 65 103
        # for feat, sharp_feat in zip(img_feats[-3:-1], img_feats_gb_sharp[-3:-1]):  # 66
        # for feat, sharp_feat in zip(img_feats[-3:-2], img_feats_gb_sharp[-3:-2]):  # 67
        # for feat, sharp_feat in zip(img_feats[-4:-2], img_feats_gb_sharp[-4:-2]):  # 68
        # for feat, sharp_feat in zip(img_feats[-4:-3], img_feats_gb_sharp[-4:-3]):  # 69
        # for feat, sharp_feat in zip(img_feats[:2], img_feats_gb_sharp[:2]):  # faster 202

        for feat, sharp_feat in zip(img_feats[-1:], img_feats_gb_sharp[-1:]):  # mask2former233 torch.Size([2, 2048, 10, 10])深层
        # for feat, sharp_feat in zip(img_feats[-2:], img_feats_gb_sharp[-2:]):  # mask2former234 torch.Size([2, 256, 80, 80])；512, 80, 80])深两层

            sharp_feat = F.normalize(sharp_feat, p=2, dim=1)  # 对通道进行 L2 范数归一化
            feat = F.normalize(feat, p=2, dim=1)
            # KL_loss += F.kl_div(F.log_softmax(sharp_feat, dim=1), F.softmax(feat, dim=1), reduction='batchmean')  # 最后一层0.03 # 81之前
            # MSE_loss = F.mse_loss(feat, sharp_feat)  # 最后一层0.003 # 突然发现MSE的loss都没有进行+=累积。。。。
            MSE_loss += F.mse_loss(feat, sharp_feat)  # 要改成这种形式

        # img_feats1 = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        # 第1步: 将元组转换为列表
        img_feats_list = list(img_feats)
        # 第2步: 在列表中进行修改
        # img_feats_list[0] = self.ETB(img_feats_list[0])  # 修改操作
        # img_feats_list[1] = self.ETB512(img_feats_list[1])  # 修改操作

        img_feats_list[-1] = self.ETB(img_feats_list[-1])  # 修改操作 233 234
        # img_feats_list[-2] = self.ETB1024(img_feats_list[-2])  # 修改操作 234

        # 第3步: 将列表转换回元组
        img_feats1 = tuple(img_feats_list)
        losses = self.panoptic_head.loss(img_feats1, batch_data_samples)
        # # todo 添加 Kl_loss 2024/12/12
        # # losses['kl_loss'] = KL_loss*2
        losses['MSE_loss'] = MSE_loss
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances' and `pred_panoptic_seg`. And the
            ``pred_instances`` usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
                - masks (Tensor): Has a shape (num_instances, H, W).

            And the ``pred_panoptic_seg`` contains the following key

                - sem_seg (Tensor): panoptic segmentation mask, has a
                    shape (1, h, w).
        """
        feats = self.extract_feat(batch_inputs)
        # 第1步: 将元组转换为列表
        img_feats_list = list(feats)
        # 第2步: 在列表中进行修改
        # img_feats_list[0] = self.ETB(img_feats_list[0])  # 修改操作
        # img_feats_list[1] = self.ETB512(img_feats_list[1])  # 修改操作

        img_feats_list[-1] = self.ETB(img_feats_list[-1])  # 修改操作 233 234
        # img_feats_list[-2] = self.ETB1024(img_feats_list[-2])  # 修改操作 234

        # 第3步: 将列表转换回元组
        feats = tuple(img_feats_list)
        mask_cls_results, mask_pred_results = self.panoptic_head.predict(
            feats, batch_data_samples)
        results_list = self.panoptic_fusion_head.predict(
            mask_cls_results,
            mask_pred_results,
            batch_data_samples,
            rescale=rescale)
        results = self.add_pred_to_datasample(batch_data_samples, results_list)

        return results

    def add_pred_to_datasample(self, data_samples: SampleList,
                               results_list: List[dict]) -> SampleList:
        """Add predictions to `DetDataSample`.

        Args:
            data_samples (list[:obj:`DetDataSample`], optional): A batch of
                data samples that contain annotations and predictions.
            results_list (List[dict]): Instance segmentation, segmantic
                segmentation and panoptic segmentation results.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances' and `pred_panoptic_seg`. And the
            ``pred_instances`` usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
                - masks (Tensor): Has a shape (num_instances, H, W).

            And the ``pred_panoptic_seg`` contains the following key

                - sem_seg (Tensor): panoptic segmentation mask, has a
                    shape (1, h, w).
        """
        for data_sample, pred_results in zip(data_samples, results_list):
            if 'pan_results' in pred_results:
                data_sample.pred_panoptic_seg = pred_results['pan_results']

            if 'ins_results' in pred_results:
                data_sample.pred_instances = pred_results['ins_results']

            assert 'sem_results' not in pred_results, 'segmantic ' \
                'segmentation results are not supported yet.'

        return data_samples

    def _forward(self, batch_inputs: Tensor,
                 batch_data_samples: SampleList) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            tuple[List[Tensor]]: A tuple of features from ``panoptic_head``
            forward.
        """
        feats = self.extract_feat(batch_inputs)
        results = self.panoptic_head.forward(feats, batch_data_samples)
        return results
