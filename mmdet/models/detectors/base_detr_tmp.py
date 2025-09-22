# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABCMeta, abstractmethod
from typing import Dict, List, Tuple, Union

from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from .base import BaseDetector

import torch
import matplotlib.pyplot as plt
from PIL import Image
import os

from ..layers import ETB
from ..layers import apply_gaussian_filter_pytorch
from ..layers import apply_gaussian_filter_to_image  # 去除黑边的版本
from ..layers import apply_gaussian_filter_to_image_cv2  # cv2版本
from ..layers import apply_medianBlur_filter_to_image_cv2  # cv2版本中值滤波
from ..layers import apply_gaussian_filter_to_image_cv2_orginal_image  # cv2版本 应用在原始图像而不是特征上，不需要for循环考虑多尺度特征的处理

from ..layers import add_gaussian_noise  # 试试加噪声而不是滤波
from ..layers import downsample_and_expand  # 试试下采样加上采样
import torch.nn.functional as F
@MODELS.register_module()
class DetectionTransformer(BaseDetector, metaclass=ABCMeta):
    r"""Base class for Detection Transformer.

    In Detection Transformer, an encoder is used to process output features of
    neck, then several queries interact with the encoder features using a
    decoder and do the regression and classification with the bounding box
    head.

    Args:
        backbone (:obj:`ConfigDict` or dict): Config of the backbone.
        neck (:obj:`ConfigDict` or dict, optional): Config of the neck.
            Defaults to None.
        encoder (:obj:`ConfigDict` or dict, optional): Config of the
            Transformer encoder. Defaults to None.
        decoder (:obj:`ConfigDict` or dict, optional): Config of the
            Transformer decoder. Defaults to None.
        bbox_head (:obj:`ConfigDict` or dict, optional): Config for the
            bounding box head module. Defaults to None.
        positional_encoding (:obj:`ConfigDict` or dict, optional): Config
            of the positional encoding module. Defaults to None.
        num_queries (int, optional): Number of decoder query in Transformer.
            Defaults to 100.
        train_cfg (:obj:`ConfigDict` or dict, optional): Training config of
            the bounding box head module. Defaults to None.
        test_cfg (:obj:`ConfigDict` or dict, optional): Testing config of
            the bounding box head module. Defaults to None.
        data_preprocessor (dict or ConfigDict, optional): The pre-process
            config of :class:`BaseDataPreprocessor`.  it usually includes,
            ``pad_size_divisor``, ``pad_value``, ``mean`` and ``std``.
            Defaults to None.
        init_cfg (:obj:`ConfigDict` or dict, optional): the config to control
            the initialization. Defaults to None.
    """

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 encoder: OptConfigType = None,
                 decoder: OptConfigType = None,
                 bbox_head: OptConfigType = None,
                 positional_encoding: OptConfigType = None,
                 num_queries: int = 100,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None
                 , cam=False  # TODO 添加一个是否可视化的判断
                 , visualization_sampling_point = False # TODO 添加一个是否可视化采样点的判断
                 ) -> None:
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.cam = cam
        self.visualization_sampling_point = visualization_sampling_point
        # process args
        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.encoder = encoder
        self.decoder = decoder
        self.positional_encoding = positional_encoding
        self.num_queries = num_queries

        # init model layers
        self.backbone = MODELS.build(backbone)
        if neck is not None:
            self.neck = MODELS.build(neck)
        self.bbox_head = MODELS.build(bbox_head)
        self._init_layers()
        self.ETB = ETB(self.decoder.embed_dims, self.decoder.embed_dims)
        # self.ETBv1 = ETB(self.decoder.embed_dims, self.decoder.embed_dims)
        # self.ETBv2 = ETB(self.decoder.embed_dims, self.decoder.embed_dims)

    @abstractmethod
    def _init_layers(self) -> None:
        """Initialize layers except for backbone, neck and bbox_head."""
        pass

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (bs, dim, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components
        """
        # done 120-198整个屏蔽掉来恢复loss版本
        img_feats = self.extract_feat(batch_inputs)

        # head_inputs_dict = self.forward_transformer(img_feats,
        #                                             batch_data_samples)
        # # # todo 尝试直接对图像进行高斯滤波，因为只有原始信息的破坏才能保证是真的模糊了边缘和纹理2024/12/16
        # batch_inputs_gb = apply_gaussian_filter_to_image_cv2_orginal_image(batch_inputs, kernel_size=3, sigma=5)  # 制造模糊边缘的图像
        # # batch_inputs_gb = apply_gaussian_filter_to_image_cv2_orginal_image(batch_inputs, kernel_size=5, sigma=0.1)  # 制造模糊边缘的图像

        # # todo 尝试使用高斯噪声而不是滤波，和上面的滤波不同时使用 2025/1/13 129 130
        # batch_inputs_gb = add_gaussian_noise(batch_inputs, mean=0, std=0.2)  # 制造带有噪声的低质图像
        # batch_inputs_gb = add_gaussian_noise(batch_inputs, mean=0, std=1)  # 制造带有噪声的低质图像 130v2 0.5 130v3 1

        # # todo 尝试使用下采样处理 2025/1/13 131
        batch_inputs_gb = downsample_and_expand(batch_inputs, scale_factor=0.25) # 132
        # batch_inputs_gb = downsample_and_expand(batch_inputs, scale_factor=0.33)  # 132v2 0.33 132v3 0.2


        img_feats_gb = self.extract_feat(batch_inputs_gb)  # 提取模糊图像的特征

        # 使用ETB处理img_feats_gb得到img_feats_gb_sharp的估计值，备用，用来和真正的img_feats进行对比
        img_feats_gb_sharp = tuple(self.ETB(feat) for feat in img_feats_gb)


        KL_loss = 0
        MSE_loss = 0
        # for feat, sharp_feat in zip(img_feats[:], img_feats_gb_sharp[:]):  # 48 51 70 85 95 100
        # for feat, sharp_feat in zip(img_feats[-1:], img_feats_gb_sharp[-1:]):  # 49 55 59 62 63 82 96 101 108
        # for feat, sharp_feat in zip(img_feats[:1], img_feats_gb_sharp[:1]):  # 50 97
        # for feat, sharp_feat in zip(img_feats[-2:-1], img_feats_gb_sharp[-2:-1]):  # 52 60 84 98 104
        for feat, sharp_feat in zip(img_feats[-2:], img_feats_gb_sharp[-2:]):  # 61 83 99 102 106 107 best
        # for feat, sharp_feat in zip(img_feats[-3:], img_feats_gb_sharp[-3:]):  # 65 103
        # for feat, sharp_feat in zip(img_feats[-3:-1], img_feats_gb_sharp[-3:-1]):  # 66
        # for feat, sharp_feat in zip(img_feats[-3:-2], img_feats_gb_sharp[-3:-2]):  # 67
        # for feat, sharp_feat in zip(img_feats[-4:-2], img_feats_gb_sharp[-4:-2]):  # 68
        # for feat, sharp_feat in zip(img_feats[-4:-3], img_feats_gb_sharp[-4:-3]):  # 69

            sharp_feat = F.normalize(sharp_feat, p=2, dim=1)  # 对通道进行 L2 范数归一化
            feat = F.normalize(feat, p=2, dim=1)
            # KL_loss += F.kl_div(F.log_softmax(sharp_feat, dim=1), F.softmax(feat, dim=1), reduction='batchmean')  # 最后一层0.03 # 81之前
            # MSE_loss = F.mse_loss(feat, sharp_feat)  # 最后一层0.003 # 突然发现MSE的loss都没有进行+=累积。。。。
            MSE_loss += F.mse_loss(feat, sharp_feat)  # 要改成这种形式

        img_feats1 = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        head_inputs_dict = self.forward_transformer(img_feats1, batch_data_samples)


        # # todo 第二层，不需要归零loss值，注意img_feats1和img_feats_gb_sharp1之间的关系，需要得到最强的img_feats2来进行预测
        # img_feats_gb_sharp1 = tuple(self.ETB(feat) for feat in img_feats_gb_sharp)
        # for feat, sharp_feat in zip(img_feats1[-2:], img_feats_gb_sharp1[-2:]):  # 61 83 99 102 106 107
        #     sharp_feat = F.normalize(sharp_feat, p=2, dim=1)  # 对通道进行 L2 范数归一化
        #     feat = F.normalize(feat, p=2, dim=1)
        #     # KL_loss += F.kl_div(F.log_softmax(sharp_feat, dim=1), F.softmax(feat, dim=1), reduction='batchmean')  # 最后一层0.03 # 81之前
        #     # MSE_loss = F.mse_loss(feat, sharp_feat)  # 最后一层0.003 # 突然发现MSE的loss都没有进行+=累积。。。。
        #     MSE_loss += F.mse_loss(feat, sharp_feat)  # 要改成这种形式
        #
        # img_feats2 = tuple(self.ETB(feat) for feat in img_feats1)  # 用正常的特征经过ETB得到informative的特征来预测
        # head_inputs_dict = self.forward_transformer(img_feats2, batch_data_samples)

        # # todo 第三层，不需要归零loss值，注意img_feats1和img_feats_gb_sharp1之间的关系，需要得到最强的img_feats2来进行预测
        # img_feats_gb_sharp2 = tuple(self.ETB(feat) for feat in img_feats_gb_sharp1)
        # for feat, sharp_feat in zip(img_feats2[-2:], img_feats_gb_sharp2[-2:]):  # 61 83 99 102 106 107
        #     sharp_feat = F.normalize(sharp_feat, p=2, dim=1)  # 对通道进行 L2 范数归一化
        #     feat = F.normalize(feat, p=2, dim=1)
        #     # KL_loss += F.kl_div(F.log_softmax(sharp_feat, dim=1), F.softmax(feat, dim=1), reduction='batchmean')  # 最后一层0.03 # 81之前
        #     # MSE_loss = F.mse_loss(feat, sharp_feat)  # 最后一层0.003 # 突然发现MSE的loss都没有进行+=累积。。。。
        #     MSE_loss += F.mse_loss(feat, sharp_feat)  # 要改成这种形式
        #
        # img_feats3 = tuple(self.ETB(feat) for feat in img_feats2)  # 用正常的特征经过ETB得到informative的特征来预测
        # head_inputs_dict = self.forward_transformer(img_feats3, batch_data_samples)


        losses = self.bbox_head.loss(
            **head_inputs_dict, batch_data_samples=batch_data_samples)

        # # todo 添加 Kl_loss 2024/12/12
        # # losses['kl_loss'] = KL_loss*2
        losses['MSE_loss'] = MSE_loss
        return losses

        # # done 测测单独使用FSTB
        # img_feats = self.extract_feat(batch_inputs)
        #
        # img_feats1 = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        # head_inputs_dict = self.forward_transformer(img_feats1, batch_data_samples)
        #
        # losses = self.bbox_head.loss(
        #     **head_inputs_dict, batch_data_samples=batch_data_samples)
        #
        # return losses

        # # done base
        # img_feats = self.extract_feat(batch_inputs)
        #
        # head_inputs_dict = self.forward_transformer(img_feats, batch_data_samples)
        #
        # losses = self.bbox_head.loss(
        #     **head_inputs_dict, batch_data_samples=batch_data_samples)
        #
        # return losses
    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs, has shape (bs, dim, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Detection results of the input images.
            Each DetDataSample usually contain 'pred_instances'. And the
            `pred_instances` usually contains following keys.

            - scores (Tensor): Classification scores, has a shape
              (num_instance, )
            - labels (Tensor): Labels of bboxes, has a shape
              (num_instances, ).
            - bboxes (Tensor): Has a shape (num_instances, 4),
              the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        img_feats = self.extract_feat(batch_inputs)
        # # # todo 加入 freq 需要再预测的时候统一模型 ，否则测试的时候模型不一致 2025/1/4
        img_feats = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测

        # # 对最后两个元素进行 ETB 计算
        # # 保留其他元素不变
        # img_feats = img_feats[:-2] + tuple(self.ETB(feat) for feat in img_feats[-2:])

        # img_feats = self.extract_feat(batch_inputs)
        # # # done 使用 save_fft_images 对图像进行保存 2025/3/8
        # save_fft_images(img_feats, batch_data_samples,
        #                      save_dir=r'D:\Projects\DINO_mmdet3\mmdetection\tools\save_fft_images')
        #
        # # todo 加入 freq 需要再预测的时候统一模型 ，否则测试的时候模型不一致 2025/1/4
        # img_feats = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        #
        # # done 使用 save_fft_images 对图像进行保存 2025/3/8
        # save_fft_imagesFSTN1(img_feats, batch_data_samples, save_dir=r'D:\Projects\DINO_mmdet3\mmdetection\tools\save_fft_images')
        #
        # # todo 加入 freq 需要再预测的时候统一模型 ，否则测试的时候模型不一致 2025/1/4
        # img_feats = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        #
        # # done 使用 save_fft_images 对图像进行保存 2025/3/8
        # save_fft_imagesFSTN2(img_feats, batch_data_samples,
        #                      save_dir=r'D:\Projects\DINO_mmdet3\mmdetection\tools\save_fft_images')
        #
        # # todo 加入 freq 需要再预测的时候统一模型 ，否则测试的时候模型不一致 2025/1/4
        # img_feats = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测
        #
        # # done 使用 save_fft_images 对图像进行保存 2025/3/8
        # save_fft_imagesFSTN3(img_feats, batch_data_samples,
        #                      save_dir=r'D:\Projects\DINO_mmdet3\mmdetection\tools\save_fft_images')

        # TODO 判断是否要进行cam可视化
        if self.cam == True:


            # 假设您的特征层数据存储在变量 img_feats 中
            # img_feats[0] 的形状为 torch.Size([1, 256, 21, 40])

            # 假设 batch_data_samples 是一个包含样本信息的列表
            # 我们取第一个样本的原始尺寸和图像路径
            ori_shape = batch_data_samples[0].ori_shape  # (448, 860)
            img_path = batch_data_samples[0].img_path
            imagename=os.path.basename(img_path)
            # 创建保存图像的文件夹
            save_folder = r"D:\Projects\DINO_mmdet3\mmdetection\tools\cam/test"  # 替换为您的文件夹路径
            if not os.path.exists(save_folder):
                os.makedirs(save_folder)

            # 保存原始图片
            original_img = Image.open(img_path)
            original_img.save(os.path.join(save_folder, imagename))

            # 处理特征层并保存热力图
            feature_layer = img_feats[0]  # 取出特征层

            for i in range(feature_layer.shape[1]):
                # 提取单个特征图
                feature_map = feature_layer[0, i, :, :]

                # 双线性插值调整特征图大小
                feature_map = torch.nn.functional.interpolate(feature_map.unsqueeze(0).unsqueeze(0),
                                                              size=ori_shape,
                                                              # mode='bilinear',
                                                              # align_corners=False
                                                              mode='nearest',
                                                              )
                feature_map = feature_map.squeeze(0).squeeze(0)

                # 归一化特征图
                feature_min = feature_map.min()
                feature_max = feature_map.max()
                feature_map = (feature_map - feature_min) / (feature_max - feature_min)

                # 将特征图转换为numpy数组以便可视化
                feature_map_np = feature_map.cpu().numpy()

                # 创建热力图
                plt.imshow(original_img)
                # plt.imshow(feature_map_np, cmap='jet', alpha=0.5)  # alpha 控制透明度
                plt.imshow(feature_map_np, cmap='viridis', alpha=1)  # alpha 控制透明度
                # plt.imshow(feature_map_np, cmap='plasma', alpha=0.5)  # alpha 控制透明度

                plt.axis('off')

                # 保存热力图
                plt.savefig(os.path.join(save_folder, f"{imagename}_{i}.png"), bbox_inches='tight', pad_inches=0)
                plt.close()
            feature_map_all_channel = torch.sum(feature_layer,dim=1).unsqueeze(1)
            # 双线性插值调整特征图大小
            feature_map_all_channel = torch.nn.functional.interpolate(feature_map_all_channel,
                                                          size=ori_shape,
                                                          # mode='bilinear',
                                                          # align_corners=False
                                                          mode='nearest',
                                                          )
            feature_map_all_channel = feature_map_all_channel.squeeze(0).squeeze(0)

            # 归一化特征图
            feature_min = feature_map_all_channel.min()
            feature_max = feature_map_all_channel.max()
            feature_map_all_channel = (feature_map_all_channel - feature_min) / (feature_max - feature_min)

            # 将特征图转换为numpy数组以便可视化
            feature_map_all_channel_np = feature_map_all_channel.cpu().numpy()

            # 创建热力图
            plt.imshow(original_img)
            # plt.imshow(feature_map_all_channel_np, cmap='jet', alpha=0.5)  # alpha 控制透明度
            plt.imshow(feature_map_all_channel_np, cmap='viridis', alpha=1)  # alpha 控制透明度
            # plt.imshow(feature_map_all_channel_np, cmap='plasma', alpha=0.5)  # alpha 控制透明度

            plt.axis('off')

            # 保存热力图
            plt.savefig(os.path.join(save_folder, f"{imagename}_all.png"), bbox_inches='tight', pad_inches=0)
            plt.close()

        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            batch_data_samples=batch_data_samples)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs, has shape (bs, dim, H, W).
            batch_data_samples (List[:obj:`DetDataSample`], optional): The
                batch data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[Tensor]: A tuple of features from ``bbox_head`` forward.
        """
        img_feats = self.extract_feat(batch_inputs)
        # img_feats = tuple(self.ETB(feat) for feat in img_feats)  # todo 使用ETB得在forward中加入才能测到flops 2025/3/18
        # img_feats = tuple(self.ETB(feat) for feat in img_f
        # eats)  # 用正常的特征经过ETB得到informative的特征来预测
        # img_feats = tuple(self.ETB(feat) for feat in img_feats)  # 用正常的特征经过ETB得到informative的特征来预测

        head_inputs_dict = self.forward_transformer(img_feats,
                                                    batch_data_samples)
        results = self.bbox_head.forward(**head_inputs_dict)
        return results

    def forward_transformer(self,
                            img_feats: Tuple[Tensor],
                            batch_data_samples: OptSampleList = None) -> Dict:
        """Forward process of Transformer, which includes four steps:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'. We
        summarized the parameters flow of the existing DETR-like detector,
        which can be illustrated as follow:

        .. code:: text

                 img_feats & batch_data_samples
                               |
                               V
                      +-----------------+
                      | pre_transformer |
                      +-----------------+
                          |          |
                          |          V
                          |    +-----------------+
                          |    | forward_encoder |
                          |    +-----------------+
                          |             |
                          |             V
                          |     +---------------+
                          |     |  pre_decoder  |
                          |     +---------------+
                          |         |       |
                          V         V       |
                      +-----------------+   |
                      | forward_decoder |   |
                      +-----------------+   |
                                |           |
                                V           V
                               head_inputs_dict

        Args:
            img_feats (tuple[Tensor]): Tuple of feature maps from neck. Each
                    feature map has shape (bs, dim, H, W).
            batch_data_samples (list[:obj:`DetDataSample`], optional): The
                batch data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            dict: The dictionary of bbox_head function inputs, which always
            includes the `hidden_states` of the decoder output and may contain
            `references` including the initial and intermediate references.
        """
        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)
        # todo 4/16 2024为了将deform可能进行可视化进行了接口输入调整调整
        # encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict)
        # TODO 给encoder额外加入batch_data_samples参数,需要考虑此函数是否保留了**kwargs接口，
        #  因此将deformable_detr.py中的def forward_encoder加入**kwargs接口,
        #  此外为了好控制是否进行可视化采样点，加入可视化接口visualization，encoder和decoder都需要加一个
        encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict,
                                                    batch_data_samples=batch_data_samples,
                                                    visualization=self.visualization_sampling_point)
        tmp_dec_in, head_inputs_dict = self.pre_decoder(**encoder_outputs_dict)
        decoder_inputs_dict.update(tmp_dec_in)

        # decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict)
        # TODO 同理给decoder额外加入batch_data_samples参数,需要考虑此函数是否保留了**kwargs接口，
        #  因此将dinov2_2.py中的def forward_decoder加入**kwargs接口
        #  此外为了好控制是否进行可视化采样点，加入可视化接口visualization，encoder和decoder都需要加一个
        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict,
                                                    batch_data_samples=batch_data_samples,
                                                    visualization=self.visualization_sampling_point)  # decoder输出包含6层decoder的输出feat，和reference points7个代表是预测结果，但是LFT还需要叠加一次下一层预测偏移量所以这里需要保存下来备用

        head_inputs_dict.update(decoder_outputs_dict)
        return head_inputs_dict

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor, has shape (bs, dim, H, W).

        Returns:
            tuple[Tensor]: Tuple of feature maps from neck. Each feature map
            has shape (bs, dim, H, W).
        """
        x = self.backbone(batch_inputs)
        if self.with_neck:
            x = self.neck(x)
        return x

    @abstractmethod
    def pre_transformer(
            self,
            img_feats: Tuple[Tensor],
            batch_data_samples: OptSampleList = None) -> Tuple[Dict, Dict]:
        """Process image features before feeding them to the transformer.

        Args:
            img_feats (tuple[Tensor]): Tuple of feature maps from neck. Each
                feature map has shape (bs, dim, H, W).
            batch_data_samples (list[:obj:`DetDataSample`], optional): The
                batch data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[dict, dict]: The first dict contains the inputs of encoder
            and the second dict contains the inputs of decoder.

            - encoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_encoder()`, which includes 'feat', 'feat_mask',
              'feat_pos', and other algorithm-specific arguments.
            - decoder_inputs_dict (dict): The keyword args dictionary of
              `self.forward_decoder()`, which includes 'memory_mask', and
              other algorithm-specific arguments.
        """
        pass

    @abstractmethod
    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, **kwargs) -> Dict:
        """Forward with Transformer encoder.

        Args:
            feat (Tensor): Sequential features, has shape (bs, num_feat_points,
                dim).
            feat_mask (Tensor): ByteTensor, the padding mask of the features,
                has shape (bs, num_feat_points).
            feat_pos (Tensor): The positional embeddings of the features, has
                shape (bs, num_feat_points, dim).

        Returns:
            dict: The dictionary of encoder outputs, which includes the
            `memory` of the encoder output and other algorithm-specific
            arguments.
        """
        pass

    @abstractmethod
    def pre_decoder(self, memory: Tensor, **kwargs) -> Tuple[Dict, Dict]:
        """Prepare intermediate variables before entering Transformer decoder,
        such as `query`, `query_pos`, and `reference_points`.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).

        Returns:
            tuple[dict, dict]: The first dict contains the inputs of decoder
            and the second dict contains the inputs of the bbox_head function.

            - decoder_inputs_dict (dict): The keyword dictionary args of
              `self.forward_decoder()`, which includes 'query', 'query_pos',
              'memory', and other algorithm-specific arguments.
            - head_inputs_dict (dict): The keyword dictionary args of the
              bbox_head functions, which is usually empty, or includes
              `enc_outputs_class` and `enc_outputs_class` when the detector
              support 'two stage' or 'query selection' strategies.
        """
        pass

    @abstractmethod
    def forward_decoder(self, query: Tensor, query_pos: Tensor, memory: Tensor,
                        **kwargs) -> Dict:
        """Forward with Transformer decoder.

        Args:
            query (Tensor): The queries of decoder inputs, has shape
                (bs, num_queries, dim).
            query_pos (Tensor): The positional queries of decoder inputs,
                has shape (bs, num_queries, dim).
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).

        Returns:
            dict: The dictionary of decoder outputs, which includes the
            `hidden_states` of the decoder output, `references` including
            the initial and intermediate reference_points, and other
            algorithm-specific arguments.
        """
        pass
# 封装一个傅里叶变换可视化的函数
import torch
import numpy as np
import os
import matplotlib.pyplot as plt

def save_fft_images(img_feats, batch_data_samples, save_dir='./fft_images'):
    """
    对输入的特征图进行FFT变换，提取幅值和相位，保存为图像文件。

    Args:
        img_feats (Tensor): 输入的特征图，形状为 [1, C, H, W]。
        batch_data_samples (list): 包含图片元信息的批数据列表。
        save_dir (str): 保存图片的文件夹路径，默认 './fft_images'。
    """
    # 获取第一张图像的 ID
    img_id = batch_data_samples[0].metainfo['img_id']

    # 计算FFT并提取幅值和相位
    img_feats = img_feats[0][0,:,:,:]  # 获取第一个样本，形状为 [b,C, H, W]=torch.Size([1, 3, 42, 80])
    fft_result = torch.fft.fftn(img_feats, dim=(1, 2))  # 对空间维度进行FFT变换
    # 将零频率成分移到中心
    fft_result = fftshift_torch(fft_result)
    # 提取幅值和相位
    magnitude = torch.abs(fft_result)  # 幅值
    phase = torch.angle(fft_result)  # 相位

    # 对幅值进行对数缩放以便更好展示
    magnitude_log = torch.log(magnitude + 1e-6)  # 避免 log(0) 出现问题
    magnitude_log = magnitude_log / magnitude_log.max()  # 归一化到 [0, 1]

    # 将相位映射到 [0, 1]
    phase = (phase + np.pi) / (2 * np.pi)  # 映射到 [0, 1]

    # 创建保存目录（如果没有的话）
    os.makedirs(save_dir, exist_ok=True)

    # 选择保存第一个通道的幅值图像
    magnitude_img = magnitude_log[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_magnitude.png"), magnitude_img, cmap='viridis')

    # 选择保存第一个通道的相位图像
    phase_img = phase[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_phase.png"), phase_img, cmap='viridis')

    print(f"Saved magnitude and phase images for {img_id}")
def save_fft_imagesFSTN1(img_feats, batch_data_samples, save_dir='./fft_images'):
    """
    对输入的特征图进行FFT变换，提取幅值和相位，保存为图像文件。

    Args:
        img_feats (Tensor): 输入的特征图，形状为 [1, C, H, W]。
        batch_data_samples (list): 包含图片元信息的批数据列表。
        save_dir (str): 保存图片的文件夹路径，默认 './fft_images'。
    """
    # 获取第一张图像的 ID
    img_id = batch_data_samples[0].metainfo['img_id']

    # 计算FFT并提取幅值和相位
    img_feats = img_feats[0][0,:,:,:]  # 获取第一个样本，形状为 [b,C, H, W]=torch.Size([1, 3, 42, 80])
    fft_result = torch.fft.fftn(img_feats, dim=(1, 2))  # 对空间维度进行FFT变换
    # 将零频率成分移到中心
    fft_result = fftshift_torch(fft_result)
    # 提取幅值和相位
    magnitude = torch.abs(fft_result)  # 幅值
    phase = torch.angle(fft_result)  # 相位

    # 对幅值进行对数缩放以便更好展示
    magnitude_log = torch.log(magnitude + 1e-6)  # 避免 log(0) 出现问题
    magnitude_log = magnitude_log / magnitude_log.max()  # 归一化到 [0, 1]

    # 将相位映射到 [0, 1]
    phase = (phase + np.pi) / (2 * np.pi)  # 映射到 [0, 1]

    # 创建保存目录（如果没有的话）
    os.makedirs(save_dir, exist_ok=True)

    # 选择保存第一个通道的幅值图像
    magnitude_img = magnitude_log[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_magnitude_FSTN1.png"), magnitude_img, cmap='viridis')

    # 选择保存第一个通道的相位图像
    phase_img = phase[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_phase_FSTN1.png"), phase_img, cmap='viridis')

    print(f"Saved magnitude and phase images for {img_id}")

def save_fft_imagesFSTN2(img_feats, batch_data_samples, save_dir='./fft_images'):
    """
    对输入的特征图进行FFT变换，提取幅值和相位，保存为图像文件。

    Args:
        img_feats (Tensor): 输入的特征图，形状为 [1, C, H, W]。
        batch_data_samples (list): 包含图片元信息的批数据列表。
        save_dir (str): 保存图片的文件夹路径，默认 './fft_images'。
    """
    # 获取第一张图像的 ID
    img_id = batch_data_samples[0].metainfo['img_id']

    # 计算FFT并提取幅值和相位
    img_feats = img_feats[0][0,:,:,:]  # 获取第一个样本，形状为 [b,C, H, W]=torch.Size([1, 3, 42, 80])
    fft_result = torch.fft.fftn(img_feats, dim=(1, 2))  # 对空间维度进行FFT变换
    # 将零频率成分移到中心
    fft_result = fftshift_torch(fft_result)
    # 提取幅值和相位
    magnitude = torch.abs(fft_result)  # 幅值
    phase = torch.angle(fft_result)  # 相位

    # 对幅值进行对数缩放以便更好展示
    magnitude_log = torch.log(magnitude + 1e-6)  # 避免 log(0) 出现问题
    magnitude_log = magnitude_log / magnitude_log.max()  # 归一化到 [0, 1]

    # 将相位映射到 [0, 1]
    phase = (phase + np.pi) / (2 * np.pi)  # 映射到 [0, 1]

    # 创建保存目录（如果没有的话）
    os.makedirs(save_dir, exist_ok=True)

    # 选择保存第一个通道的幅值图像
    magnitude_img = magnitude_log[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_magnitude_FSTN2.png"), magnitude_img, cmap='viridis')

    # 选择保存第一个通道的相位图像
    phase_img = phase[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_phase_FSTN2.png"), phase_img, cmap='viridis')

    print(f"Saved magnitude and phase images for {img_id}")
def save_fft_imagesFSTN3(img_feats, batch_data_samples, save_dir='./fft_images'):
    """
    对输入的特征图进行FFT变换，提取幅值和相位，保存为图像文件。

    Args:
        img_feats (Tensor): 输入的特征图，形状为 [1, C, H, W]。
        batch_data_samples (list): 包含图片元信息的批数据列表。
        save_dir (str): 保存图片的文件夹路径，默认 './fft_images'。
    """
    # 获取第一张图像的 ID
    img_id = batch_data_samples[0].metainfo['img_id']

    # 计算FFT并提取幅值和相位
    img_feats = img_feats[0][0,:,:,:]  # 获取第一个样本，形状为 [b,C, H, W]=torch.Size([1, 3, 42, 80])
    fft_result = torch.fft.fftn(img_feats, dim=(1, 2))  # 对空间维度进行FFT变换
    # 将零频率成分移到中心
    fft_result = fftshift_torch(fft_result)
    # 提取幅值和相位
    magnitude = torch.abs(fft_result)  # 幅值
    phase = torch.angle(fft_result)  # 相位

    # 对幅值进行对数缩放以便更好展示
    magnitude_log = torch.log(magnitude + 1e-6)  # 避免 log(0) 出现问题
    magnitude_log = magnitude_log / magnitude_log.max()  # 归一化到 [0, 1]

    # 将相位映射到 [0, 1]
    phase = (phase + np.pi) / (2 * np.pi)  # 映射到 [0, 1]

    # 创建保存目录（如果没有的话）
    os.makedirs(save_dir, exist_ok=True)

    # 选择保存第一个通道的幅值图像
    magnitude_img = magnitude_log[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_magnitude_FSTN3.png"), magnitude_img, cmap='viridis')

    # 选择保存第一个通道的相位图像
    phase_img = phase[0].cpu().numpy()  # 选择第一个通道，转为numpy数组
    plt.imsave(os.path.join(save_dir, f"{img_id}_phase_FSTN3.png"), phase_img, cmap='viridis')

    print(f"Saved magnitude and phase images for {img_id}")

def fftshift_torch(x):
    """
    将PyTorch张量的零频率成分移到频谱中心。
    :param x: 输入张量，形状为 [B, C, H, W] 或其他多维数组
    :return: 移动零频率成分到中心的张量
    """
    # 获取图像的空间维度（高度和宽度）
    H, W = x.shape[-2], x.shape[-1]

    # 计算偏移量，目的是将零频率移到中心
    shift_x = (H // 2, W // 2)

    # 使用torch.roll进行移位操作
    return torch.roll(x, shifts=shift_x, dims=(-2, -1))