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
from ..layers import add_gaussian_noise  # 试试加噪声而不是滤波
from ..layers import downsample_and_expand  # 试试下采样加上采样
@MODELS.register_module()
class FasterRCNN_freq(TwoStageDetector):
    """Implementation of `Faster R-CNN <https://arxiv.org/abs/1506.01497>`_"""

    def __init__(self,
                 backbone: ConfigType,
                 rpn_head: ConfigType,
                 roi_head: ConfigType,
                 train_cfg: ConfigType,
                 test_cfg: ConfigType,
                 neck: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None
                 , cam=False  # TODO 添加一个是否可视化的判断
                 , visualization_sampling_point=False  # TODO 添加一个是否可视化采样点的判断
                 ) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            init_cfg=init_cfg,
            data_preprocessor=data_preprocessor
        )
        self.cam = cam
        self.visualization_sampling_point = visualization_sampling_point
        self.ETB = ETB(self.neck.out_channels, self.neck.out_channels)
        # self.ETB512 = ETB(self.neck.out_channels*2, self.neck.out_channels*2)

    # def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
    #     """Extract features.
    #
    #     Args:
    #         batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).
    #
    #     Returns:
    #         tuple[Tensor]: Multi-level features that may have
    #         different resolutions.
    #     """
    #     # x = self.backbone(batch_inputs)
    #
    #
    #     img_feats = self.backbone(batch_inputs)
    #     # todo 尝试直接对图像进行高斯滤波，因为只有原始信息的破坏才能保证是真的模糊了边缘和纹理2024/12/16
    #     batch_inputs_gb = apply_gaussian_filter_to_image_cv2_orginal_image(batch_inputs, kernel_size=3, sigma=5)  # 制造模糊边缘的图像
    #     img_feats_gb = self.backbone(batch_inputs_gb)   # 提取模糊图像的特征
    #
    #     # 使用ETB处理img_feats_gb得到img_feats_gb_sharp的估计值，备用，用来和真正的img_feats进行对比
    #     # img_feats_gb_sharp = tuple(self.ETB(feat) for feat in img_feats_gb)
    #     img_feats_gb_sharp = img_feats_gb
    #     # 只对256通道ETB 2024/12/19
    #     # img_feats_gb_sharp[0] = self.ETB(img_feats_gb[0])
    #     # 第1步: 将元组转换为列表
    #     img_feats_gb_sharp_list = list(img_feats_gb_sharp)
    #     # 第2步: 在列表中进行修改
    #     img_feats_gb_sharp_list[0] = self.ETB(img_feats_gb[0])  # 修改操作
    #     # img_feats_gb_sharp_list[1] = self.ETB512(img_feats_gb[1])  # 修改操作
    #     # 第3步: 将列表转换回元组
    #     img_feats_gb_sharp = tuple(img_feats_gb_sharp_list)
    #
    #     # KL_loss = 0
    #     MSE_loss = 0
    #     # for feat, sharp_feat in zip(img_feats[:], img_feats_gb_sharp[:]):  # 48 51 70 85 95 100
    #     # for feat, sharp_feat in zip(img_feats[-1:], img_feats_gb_sharp[-1:]):  # 49 55 59 62 63 82 96 101 108
    #     # for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # 50 97
    #     # for feat, sharp_feat in zip(img_feats[-2:-1], img_feats_gb_sharp[-2:-1]):  # 52 60 84 98 104
    #     # for feat, sharp_feat in zip(img_feats[-2:], img_feats_gb_sharp[-2:]):  # 61 83 99 102 106 107
    #     # for feat, sharp_feat in zip(img_feats[-3:], img_feats_gb_sharp[-3:]):  # 65 103
    #     # for feat, sharp_feat in zip(img_feats[-3:-1], img_feats_gb_sharp[-3:-1]):  # 66
    #     # for feat, sharp_feat in zip(img_feats[-3:-2], img_feats_gb_sharp[-3:-2]):  # 67
    #     # for feat, sharp_feat in zip(img_feats[-4:-2], img_feats_gb_sharp[-4:-2]):  # 68
    #     # for feat, sharp_feat in zip(img_feats[-4:-3], img_feats_gb_sharp[-4:-3]):  # 69
    #     # for feat, sharp_feat in zip(img_feats[:2], img_feats_gb_sharp[:2]):  # faster 202
    #     for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # faster 213
    #
    #         sharp_feat = F.normalize(sharp_feat, p=2, dim=1)  # 对通道进行 L2 范数归一化
    #         feat = F.normalize(feat, p=2, dim=1)
    #         # KL_loss += F.kl_div(F.log_softmax(sharp_feat, dim=1), F.softmax(feat, dim=1), reduction='batchmean')  # 最后一层0.03 # 81之前
    #         # MSE_loss = F.mse_loss(feat, sharp_feat)  # 最后一层0.003 # 突然发现MSE的loss都没有进行+=累积。。。。
    #         MSE_loss += F.mse_loss(feat, sharp_feat)  # 要改成这种形式
    #
    #     # img_feats1 = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
    #     # 第1步: 将元组转换为列表
    #     img_feats_list = list(img_feats)
    #     # 第2步: 在列表中进行修改
    #     img_feats_list[0] = self.ETB(img_feats_list[0])  # 修改操作
    #     # img_feats_list[1] = self.ETB512(img_feats_list[1])  # 修改操作
    #     # 第3步: 将列表转换回元组
    #     img_feats1 = tuple(img_feats_list)
    #     if self.with_neck:
    #         x = self.neck(img_feats1)  # todo 其实使用这个输出的x就能直接使用detr形式的特征了。。因为特征都被规整到了256通道数。不对，这里已经过了FPN了，特征太凝练了，不太好，但是还是可以试试
    #     return x, MSE_loss*2
    #
    #     # return x, KL_loss

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        x = self.backbone(batch_inputs)

        if self.with_neck:
            img_feats = self.neck(x)  # todo 其实使用这个输出的x就能直接使用detr形式的特征了。。因为特征都被规整到了256通道数。不对，这里已经过了FPN了，特征太凝练了，不太好，但是还是可以试试


        # # todo 尝试直接对图像进行高斯滤波，因为只有原始信息的破坏才能保证是真的模糊了边缘和纹理2024/12/16 mask247
        # batch_inputs_gb = apply_gaussian_filter_to_image_cv2_orginal_image(batch_inputs, kernel_size=3, sigma=5)  # 制造模糊边缘的图像

        # todo 尝试使用高斯噪声而不是滤波，和上面的滤波不同时使用 2025/1/13 129 130 rt242 mask247v3
        batch_inputs_gb = add_gaussian_noise(batch_inputs, mean=0, std=0.2)  # 制造带有噪声的低质图像
        # # todo 尝试使用下采样处理 2025/1/13 131 rt240 rt243 mask247v2
        # batch_inputs_gb = downsample_and_expand(batch_inputs, scale_factor=0.25)
        img_feats_gb = self.backbone(batch_inputs_gb)  # 提取模糊图像的特征
        if self.with_neck:
            img_feats_gb = self.neck(img_feats_gb)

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

        # todo 使用 neck特征后是操作后两层 faster253
        img_feats_gb_sharp_list[-1] = self.ETB(img_feats_gb[-1])  # 修改操作
        img_feats_gb_sharp_list[-2] = self.ETB(img_feats_gb[-2])  # 修改操作

        # 第3步: 将列表转换回元组
        img_feats_gb_sharp = tuple(img_feats_gb_sharp_list)

        # KL_loss = 0
        MSE_loss = 0
        # for feat, sharp_feat in zip(img_feats[:], img_feats_gb_sharp[:]):  # 48 51 70 85 95 100
        # for feat, sharp_feat in zip(img_feats[-1:], img_feats_gb_sharp[-1:]):  # 49 55 59 62 63 82 96 101 108
        # for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # 50 97
        # for feat, sharp_feat in zip(img_feats[-2:-1], img_feats_gb_sharp[-2:-1]):  # 52 60 84 98 104
        for feat, sharp_feat in zip(img_feats[-2:], img_feats_gb_sharp[-2:]):  # 61 83 99 102 106 107 mask 251
        # for feat, sharp_feat in zip(img_feats[-3:], img_feats_gb_sharp[-3:]):  # 65 103
        # for feat, sharp_feat in zip(img_feats[-3:-1], img_feats_gb_sharp[-3:-1]):  # 66
        # for feat, sharp_feat in zip(img_feats[-3:-2], img_feats_gb_sharp[-3:-2]):  # 67
        # for feat, sharp_feat in zip(img_feats[-4:-2], img_feats_gb_sharp[-4:-2]):  # 68
        # for feat, sharp_feat in zip(img_feats[-4:-3], img_feats_gb_sharp[-4:-3]):  # 69
        # for feat, sharp_feat in zip(img_feats[:2], img_feats_gb_sharp[:2]):  # faster 202
        # for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # faster 213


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
        # return x, MSE_loss*2

        return img_feats1, MSE_loss * 2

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
        # TODO 判断是否要进行cam可视化
        img_feats = x
        if self.cam == True:
            import torch
            import matplotlib.pyplot as plt
            from PIL import Image
            import os

            # 假设您的特征层数据存储在变量 img_feats 中
            # img_feats[0] 的形状为 torch.Size([1, 256, 21, 40])

            # 假设 batch_data_samples 是一个包含样本信息的列表
            # 我们取第一个样本的原始尺寸和图像路径
            ori_shape = batch_data_samples[0].ori_shape  # (448, 860)
            img_path = batch_data_samples[0].img_path
            imagename = os.path.basename(img_path)
            # 创建保存图像的文件夹
            save_folder = r"D:\Projects\DINO_mmdet3\mmdetection\tools\cam/faster213_2048sigmoidOne"  # 替换为您的文件夹路径
            if not os.path.exists(save_folder):
                os.makedirs(save_folder)

            # 保存原始图片
            original_img = Image.open(img_path)
            original_img.save(os.path.join(save_folder, imagename))

            # 处理特征层并保存热力图
            feature_layer = img_feats[0]  # 取出特征层

            # done 使用softmax和sigmoid归一化 2025/1/3
            # # 对第 1 个维度（256维）应用 softmax
            # feature_layer = torch.softmax(feature_layer, dim=1)

            # 对后两个维度（48 和 80）应用 sigmoid
            # 由于 sigmoid 是对每个元素进行操作，因此可以直接调用
            feature_layer = torch.sigmoid(feature_layer)

            # # done 尝试变成一个通道 2025/1/3，没啥必要，因为这个代码本来就会计算全部求和的情况。
            # # 对通道维度（256维）进行求和
            # feature_layer = torch.sum(feature_layer, dim=1)  # 结果形状为 [1, 48, 80]
            #
            # # 增加一个维度使其形状变为 [1, 1, 48, 80]
            # feature_layer = feature_layer.unsqueeze(1)  # 结果形状为 [1, 1, 48, 80]
            for i in range(feature_layer.shape[1]):
                # 提取单个特征图
                feature_map = feature_layer[0, i, :, :]

                # 双线性插值调整特征图大小
                feature_map = torch.nn.functional.interpolate(feature_map.unsqueeze(0).unsqueeze(0),
                                                              size=ori_shape,
                                                              mode='bilinear',
                                                              align_corners=False)
                feature_map = feature_map.squeeze(0).squeeze(0)

                # # 归一化特征图 todo 如果使用softmax就不适用这个线性归一化了
                # feature_min = feature_map.min()
                # feature_max = feature_map.max()
                # feature_map = (feature_map - feature_min) / (feature_max - feature_min)

                # 将特征图转换为numpy数组以便可视化
                feature_map_np = feature_map.cpu().numpy()

                # 创建热力图
                plt.imshow(original_img)
                plt.imshow(feature_map_np, cmap='jet', alpha=0.5)  # alpha 控制透明度
                # plt.imshow(feature_map_np, cmap='viridis', alpha=0.5)  # alpha 控制透明度
                # plt.imshow(feature_map_np, cmap='plasma', alpha=0.5)  # alpha 控制透明度

                plt.axis('off')

                # 保存热力图
                plt.savefig(os.path.join(save_folder, f"{imagename}_{i}.png"), bbox_inches='tight', pad_inches=0)
                plt.close()
            feature_map_all_channel = torch.sum(feature_layer, dim=1).unsqueeze(1)
            # 双线性插值调整特征图大小
            feature_map_all_channel = torch.nn.functional.interpolate(feature_map_all_channel,
                                                                      size=ori_shape,
                                                                      mode='bilinear',
                                                                      align_corners=False)
            feature_map_all_channel = feature_map_all_channel.squeeze(0).squeeze(0)

            # 归一化特征图
            feature_min = feature_map_all_channel.min()
            feature_max = feature_map_all_channel.max()
            feature_map_all_channel = (feature_map_all_channel - feature_min) / (feature_max - feature_min)

            # 将特征图转换为numpy数组以便可视化
            feature_map_all_channel_np = feature_map_all_channel.cpu().numpy()

            # 创建热力图
            plt.imshow(original_img)
            plt.imshow(feature_map_all_channel_np, cmap='jet', alpha=0.5)  # alpha 控制透明度
            # plt.imshow(feature_map_all_channel_np, cmap='viridis', alpha=0.5)  # alpha 控制透明度
            # plt.imshow(feature_map_all_channel_np, cmap='plasma', alpha=0.5)  # alpha 控制透明度

            plt.axis('off')

            # 保存热力图
            plt.savefig(os.path.join(save_folder, f"{imagename}_all.png"), bbox_inches='tight', pad_inches=0)
            plt.close()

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
