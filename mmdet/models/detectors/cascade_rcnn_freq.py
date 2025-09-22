# Copyright (c) OpenMMLab. All rights reserved.
from mmdet.registry import MODELS
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from .two_stage import TwoStageDetector
import torch
from torch import Tensor
from typing import List, Tuple, Union
import copy
from mmdet.structures import SampleList

from ..layers import ETB
from ..layers import apply_gaussian_filter_pytorch
from ..layers import apply_gaussian_filter_to_image  # 去除黑边的版本
from ..layers import apply_gaussian_filter_to_image_cv2  # cv2版本
from ..layers import apply_medianBlur_filter_to_image_cv2  # cv2版本中值滤波
from ..layers import apply_gaussian_filter_to_image_cv2_orginal_image  # cv2版本 应用在原始图像而不是特征上，不需要for循环考虑多尺度特征的处理
import torch.nn.functional as F

@MODELS.register_module()
class CascadeRCNN_freq(TwoStageDetector):
    r"""Implementation of `Cascade R-CNN: Delving into High Quality Object
    Detection <https://arxiv.org/abs/1906.09756>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 rpn_head: OptConfigType = None,
                 roi_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)
        self.ETB = ETB(self.neck.out_channels, self.neck.out_channels)
        # self.ETB512 = ETB(self.neck.out_channels*2, self.neck.out_channels*2)
    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        # x = self.backbone(batch_inputs)


        img_feats = self.backbone(batch_inputs)
        # todo 尝试直接对图像进行高斯滤波，因为只有原始信息的破坏才能保证是真的模糊了边缘和纹理2024/12/16
        batch_inputs_gb = apply_gaussian_filter_to_image_cv2_orginal_image(batch_inputs, kernel_size=3, sigma=5)  # 制造模糊边缘的图像
        img_feats_gb = self.backbone(batch_inputs_gb)   # 提取模糊图像的特征

        # 使用ETB处理img_feats_gb得到img_feats_gb_sharp的估计值，备用，用来和真正的img_feats进行对比
        # img_feats_gb_sharp = tuple(self.ETB(feat) for feat in img_feats_gb)
        img_feats_gb_sharp = img_feats_gb
        # 只对256通道ETB 2024/12/19
        # img_feats_gb_sharp[0] = self.ETB(img_feats_gb[0])
        # 第1步: 将元组转换为列表
        img_feats_gb_sharp_list = list(img_feats_gb_sharp)
        # 第2步: 在列表中进行修改
        img_feats_gb_sharp_list[0] = self.ETB(img_feats_gb[0])  # 修改操作
        # img_feats_gb_sharp_list[1] = self.ETB512(img_feats_gb[1])  # 修改操作
        # 第3步: 将列表转换回元组
        img_feats_gb_sharp = tuple(img_feats_gb_sharp_list)

        KL_loss = 0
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
        for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # cascade 210

            sharp_feat = F.normalize(sharp_feat, p=2, dim=1)  # 对通道进行 L2 范数归一化
            feat = F.normalize(feat, p=2, dim=1)
            # KL_loss += F.kl_div(F.log_softmax(sharp_feat, dim=1), F.softmax(feat, dim=1), reduction='batchmean')  # 最后一层0.03 # 81之前
            # MSE_loss = F.mse_loss(feat, sharp_feat)  # 最后一层0.003 # 突然发现MSE的loss都没有进行+=累积。。。。
            MSE_loss += F.mse_loss(feat, sharp_feat)  # 要改成这种形式

        # img_feats1 = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        # 第1步: 将元组转换为列表
        img_feats_list = list(img_feats)
        # 第2步: 在列表中进行修改
        img_feats_list[0] = self.ETB(img_feats_list[0])  # 修改操作
        # img_feats_list[1] = self.ETB512(img_feats_list[1])  # 修改操作
        # 第3步: 将列表转换回元组
        img_feats1 = tuple(img_feats_list)
        if self.with_neck:
            x = self.neck(img_feats1)  # todo 其实使用这个输出的x就能直接使用detr形式的特征了。。因为特征都被规整到了256通道数。不对，这里已经过了FPN了，特征太凝练了，不太好，但是还是可以试试
        return x, MSE_loss

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components
        """
        x, loss = self.extract_feat(batch_inputs)
        # todo 需要设计一个接口，从上面的extract传出 mse loss，并且给到下面的losses dict
        losses = dict()
        losses['MSE_loss'] = loss


        # RPN forward and loss
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.rpn)
            rpn_data_samples = copy.deepcopy(batch_data_samples)
            # set cat_id of gt_labels to 0 in RPN
            for data_sample in rpn_data_samples:
                data_sample.gt_instances.labels = \
                    torch.zeros_like(data_sample.gt_instances.labels)

            rpn_losses, rpn_results_list = self.rpn_head.loss_and_predict(
                x, rpn_data_samples, proposal_cfg=proposal_cfg)
            # avoid get same name with roi_head loss
            keys = rpn_losses.keys()
            for key in list(keys):
                if 'loss' in key and 'rpn' not in key:
                    rpn_losses[f'rpn_{key}'] = rpn_losses.pop(key)
            losses.update(rpn_losses)
        else:
            assert batch_data_samples[0].get('proposals', None) is not None
            # use pre-defined proposals in InstanceData for the second stage
            # to extract ROI features.
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        roi_losses = self.roi_head.loss(x, rpn_results_list,
                                        batch_data_samples)
        losses.update(roi_losses)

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
            list[:obj:`DetDataSample`]: Return the detection results of the
            input images. The returns value is DetDataSample,
            which usually contain 'pred_instances'. And the
            ``pred_instances`` usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
                - masks (Tensor): Has a shape (num_instances, H, W).
        """

        assert self.with_bbox, 'Bbox head must be implemented.'
        x, loss_ = self.extract_feat(batch_inputs)

        # If there are no pre-defined proposals, use RPN to get proposals
        if batch_data_samples[0].get('proposals', None) is None:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        results_list = self.roi_head.predict(
            x, rpn_results_list, batch_data_samples, rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples
    # 貌似是用于测flops
    def _forward(self, batch_inputs: Tensor,
                 batch_data_samples: SampleList) -> tuple:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple: A tuple of features from ``rpn_head`` and ``roi_head``
            forward.
        """
        results = ()
        # x = self.extract_feat(batch_inputs)
        x, loss_ = self.extract_feat(batch_inputs)

        if self.with_rpn:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            assert batch_data_samples[0].get('proposals', None) is not None
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]
        roi_outs = self.roi_head.forward(x, rpn_results_list,
                                         batch_data_samples)
        results = results + (roi_outs, )
        return results