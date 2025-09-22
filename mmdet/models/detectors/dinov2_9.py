# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn.init import normal_

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList
from mmdet.utils import OptConfigType
from ..layers import (CdnQueryGenerator, DeformableDetrTransformerEncoder,
                      DinoTransformerDecoder, SinePositionalEncoding)
from ..layers import CdnQueryGeneratorv2,CdnQueryGeneratorv2HaveEmbedding
from .deformable_detr import DeformableDETR, MultiScaleDeformableAttention
from .dino import DINO


# dinov2 通过在def forward_transformer（）中self.label_embeddings=self.dn_query_generator.label_embedding取消了xavier初始化


@MODELS.register_module()
class DINOv2(DINO):
    r"""Implementation of `DINO: DETR with Improved DeNoising Anchor Boxes
    for End-to-End Object Detection <https://arxiv.org/abs/2203.03605>`_

    Code is modified from the `official github repo
    <https://github.com/IDEA-Research/DINO>`_.

    Args:
        dn_cfg (:obj:`ConfigDict` or dict, optional): Config of denoising
            query generator. Defaults to `None`.
    """

    def __init__(self, *args, dn_cfg: OptConfigType = None, **kwargs) -> None:
        super().__init__(*args,dn_cfg=dn_cfg, **kwargs)
        # assert self.as_two_stage, 'as_two_stage must be True for DINO'
        # assert self.with_box_refine, 'with_box_refine must be True for DINO'

        # self.label_embeddings=nn.Embedding(self.bbox_head.cls_out_channels,self.embed_dims)  #在dinov2中直接在父类定义label-embedding做所有类别映射的依据

        # if dn_cfg is not None:
        #     assert 'num_classes' not in dn_cfg and \
        #            'num_queries' not in dn_cfg and \
        #            'hidden_dim' not in dn_cfg, \
        #         'The three keyword args `num_classes`, `embed_dims`, and ' \
        #         '`num_matching_queries` are set in `detector.__init__()`, ' \
        #         'users should not set them in `dn_cfg` config.'
        #     dn_cfg['num_classes'] = self.bbox_head.num_classes
        #     dn_cfg['embed_dims'] = self.embed_dims
        #     dn_cfg['num_matching_queries'] = self.num_queries

        # label_embeddings_weight=self.label_embeddings.weight.detach()
        # self.label_embeddings_detach=nn.Embedding(self.num_queries,self.embed_dims)
        # self.label_embeddings_detach.weight.data=label_embeddings_weight# TODO 这样做一遍之后反而又多了一个变成了647
        # # self.label_embeddings_detach.weight.requires_grad = False
        # self.dn_query_generator = CdnQueryGeneratorv2(label_embeddings, **dn_cfg) # 加入self.label_embeddings,方便后续match部分的query也使用同样的label嵌入

        # self.dn_query_generator = CdnQueryGeneratorv2HaveEmbedding(**dn_cfg)

        self.dn_query_generator = CdnQueryGenerator(**dn_cfg)
        # self.label_embeddings = self.dn_query_generator.label_embedding
    def _init_layers(self) -> None:
        """Initialize layers except for backbone, neck and bbox_head."""
        self.positional_encoding = SinePositionalEncoding(
            **self.positional_encoding)
        self.encoder = DeformableDetrTransformerEncoder(**self.encoder)
        self.decoder = DinoTransformerDecoder(**self.decoder)
        self.embed_dims = self.encoder.embed_dims
        # self.query_embedding = nn.Embedding(self.num_queries, self.embed_dims)
        # NOTE In DINO, the query_embedding only contains content
        # queries, while in Deformable DETR, the query_embedding
        # contains both content and spatial queries, and in DETR,
        # it only contains spatial queries.

        num_feats = self.positional_encoding.num_feats
        assert num_feats * 2 == self.embed_dims, \
            f'embed_dims should be exactly 2 times of num_feats. ' \
            f'Found {self.embed_dims} and {num_feats}.'

        self.level_embed = nn.Parameter(
            torch.Tensor(self.num_feature_levels, self.embed_dims))
        self.memory_trans_fc = nn.Linear(self.embed_dims, self.embed_dims)
        self.memory_trans_norm = nn.LayerNorm(self.embed_dims)

    def init_weights(self) -> None:
        """Initialize weights for Transformer and other components."""
        super(DeformableDETR, self).init_weights()
        for coder in self.encoder, self.decoder:
            for p in coder.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)
        for m in self.modules():
            if isinstance(m, MultiScaleDeformableAttention):
                m.init_weights()
        nn.init.xavier_uniform_(self.memory_trans_fc.weight)
        # nn.init.xavier_uniform_(self.label_embeddings.weight)
        normal_(self.level_embed)

    def forward_transformer(
        self,
        img_feats: Tuple[Tensor],
        batch_data_samples: OptSampleList = None,
    ) -> Dict:
        """Forward process of Transformer.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.
        The difference is that the ground truth in `batch_data_samples` is
        required for the `pre_decoder` to prepare the query of DINO.
        Additionally, DINO inherits the `pre_transformer` method and the
        `forward_encoder` method of DeformableDETR. More details about the
        two methods can be found in `mmdet/detector/deformable_detr.py`.

        Args:
            img_feats (tuple[Tensor]): Tuple of feature maps from neck. Each
                feature map has shape (bs, dim, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            dict: The dictionary of bbox_head function inputs, which always
            includes the `hidden_states` of the decoder output and may contain
            `references` including the initial and intermediate references.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 定义一个可学习的权重作为辅助
        self.auxiliary_weight = nn.Parameter(torch.Tensor(self.bbox_head.cls_out_channels, self.embed_dims))
        nn.init.xavier_uniform_(self.auxiliary_weight)  # 使用适当的初始化方法

        # 将dn_query_generator的label_embedding的权重克隆到label_embeddings
        self.label_embeddings = nn.Embedding(self.bbox_head.cls_out_channels, self.embed_dims)
        self.label_embeddings.weight = nn.Parameter(self.dn_query_generator.label_embedding.weight.clone())

        # 在forward或其他合适的地方，结合辅助权重和label_embeddings
        self.label_embeddings.weight.data = self.label_embeddings.weight.data + self.auxiliary_weight.to(device)

        encoder_inputs_dict, decoder_inputs_dict = self.pre_transformer(
            img_feats, batch_data_samples)

        encoder_outputs_dict = self.forward_encoder(**encoder_inputs_dict)

        tmp_dec_in, head_inputs_dict = self.pre_decoder(
            **encoder_outputs_dict, batch_data_samples=batch_data_samples)
        decoder_inputs_dict.update(tmp_dec_in)

        decoder_outputs_dict = self.forward_decoder(**decoder_inputs_dict) # decoder输出包含6层decoder的输出feat，和reference points7个代表是预测结果，但是LFT还需要叠加一次下一层预测偏移量所以这里需要保存下来备用
        head_inputs_dict.update(decoder_outputs_dict)
        return head_inputs_dict

    def pre_decoder(
        self,
        memory: Tensor,
        memory_mask: Tensor,
        spatial_shapes: Tensor,
        batch_data_samples: OptSampleList = None,
    ) -> Tuple[Dict]:
        """Prepare intermediate variables before entering Transformer decoder,
        such as `query`, `query_pos`, and `reference_points`.

        Args:
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points). Will only be used when
                `as_two_stage` is `True`.
            spatial_shapes (Tensor): Spatial shapes of features in all levels.
                With shape (num_levels, 2), last dimension represents (h, w).
                Will only be used when `as_two_stage` is `True`.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.
                Defaults to None.

        Returns:
            tuple[dict]: The decoder_inputs_dict and head_inputs_dict.

            - decoder_inputs_dict (dict): The keyword dictionary args of
              `self.forward_decoder()`, which includes 'query', 'memory',
              `reference_points`, and `dn_mask`. The reference points of
              decoder input here are 4D boxes, although it has `points`
              in its name.
            - head_inputs_dict (dict): The keyword dictionary args of the
              bbox_head functions, which includes `topk_score`, `topk_coords`,
              and `dn_meta` when `self.training` is `True`, else is empty.
        """
        bs, _, c = memory.shape
        cls_out_features = self.bbox_head.cls_branches[
            self.decoder.num_layers].out_features

        output_memory, output_proposals = self.gen_encoder_output_proposals(
            memory, memory_mask, spatial_shapes)
        enc_outputs_class = self.bbox_head.cls_branches[
            self.decoder.num_layers](
                output_memory)
        enc_outputs_coord_unact = self.bbox_head.reg_branches[
            self.decoder.num_layers](output_memory) + output_proposals

        # NOTE The DINO selects top-k proposals according to scores of
        # multi-class classification, while DeformDETR, where the input
        # is `enc_outputs_class[..., 0]` selects according to scores of
        # binary classification.
        # TODO 这里需要把reference point的筛选方式改一下，并且能跟query类别匹配
        # topk_indices = torch.topk(
        #     enc_outputs_class.max(-1)[0], k=self.num_queries, dim=1)[1]
        # topk_score = torch.gather(
        #     enc_outputs_class, 1,
        #     topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
        # topk_coords_unact = torch.gather(
        #     enc_outputs_coord_unact, 1,
        #     topk_indices.unsqueeze(-1).repeat(1, 1, 4))
        # topk_coords = topk_coords_unact.sigmoid()
        # topk_coords_unact = topk_coords_unact.detach()  # top100的预测坐标预测结果0-1
        # TODO reference point按照类别各筛选self.num_queries/cls_out_features=900/15=60
        topk_coords_list = []  # 用于存放每个类别的前60个坐标
        topk_scores_list = []  # 用于存放每个类别的前60个分类置信度
        topk_coords_unact_list = []  # 用于存放每个类别的前60个非激活坐标
        num_topk = self.num_queries // cls_out_features

        for i in range(cls_out_features):
            # 提取特定类别的置信度
            class_scores = enc_outputs_class[:, :, i]

            # 获取该类别置信度最高的前60个索引
            topk_indices = torch.topk(class_scores, k=num_topk, dim=1)[1]

            # 获取对应的坐标
            coords_unact = torch.gather(
                enc_outputs_coord_unact, 1,
                topk_indices.unsqueeze(-1).repeat(1, 1, 4))
            coords = coords_unact.sigmoid()

            # 获取对应的类别得分
            class_score_topk = torch.gather(enc_outputs_class, 1, topk_indices.unsqueeze(-1).repeat(1, 1, cls_out_features))
            topk_scores_list.append(class_score_topk)

            topk_coords_list.append(coords)
            topk_coords_unact_list.append(coords_unact.detach())

        # 将结果堆叠到一个张量中
        topk_coords = torch.cat(topk_coords_list, dim=1)  # [batch_size, self.num_queries, 4]
        topk_score = torch.cat(topk_scores_list, dim=1)  # [batch_size, self.num_queries,15]
        topk_coords_unact = torch.cat(topk_coords_unact_list, dim=1)  # [batch_size, self.num_queries, 4]

        # TODO 获取match部分的query，根据预测的类别label做映射
        # # 使用torch.max从topk_score的最后一个维度中获取最大值对应的索引
        # _, max_indices = torch.max(topk_score, dim=-1)  # [batch_size, self.num_queries]
        # TODO 改成固定映射900/15为一组
        label_index = torch.zeros(bs, self.num_queries)
        # 对于tensor的每个行，每60个元素进行加1
        for i in range(self.num_queries// num_topk):
            label_index[:, i * num_topk:(i + 1) * num_topk] += i
        device=self.label_embeddings.weight.device
        label_index=label_index.to(device).long()
        query = self.label_embeddings(label_index)
        # TODO 检查一下shape是否一致query和match query这个地方需要得到 bs，900，256
        # TODO 改成coco数据集会存在900/80不能整除的问题后续可能需要处理一下，比如将余数部分进行padding？或者放弃进行loss梯度回传，loss_weight=0

        # query = self.query_embedding.weight[:, None, :]  # TODO:这里需要重新定义一个方法去生成query，并且还得生成一个掩码，此外还得将reference point和这个里面的类别对应；需要改一下predecoder和dn_mask
        # query = query.repeat(1, bs, 1).transpose(0, 1)
        if self.training: # TODO 搞清楚这里训练和测试过程中reference_points的区别，看懂dn_query_generator的理论基础
            dn_label_query, dn_bbox_query, dn_mask, dn_meta = \
                self.dn_query_generator(batch_data_samples)
            query = torch.cat([dn_label_query, query], dim=1)
            reference_points = torch.cat([dn_bbox_query, topk_coords_unact],
                                         dim=1)
        else:
            reference_points = topk_coords_unact
            dn_mask, dn_meta = None, None
        reference_points = reference_points.sigmoid()

        decoder_inputs_dict = dict(
            query=query,
            memory=memory,
            reference_points=reference_points,
            dn_mask=dn_mask)
        # NOTE DINO calculates encoder losses on scores and coordinates
        # of selected top-k encoder queries, while DeformDETR is of all
        # encoder queries.
        head_inputs_dict = dict(
            enc_outputs_class=topk_score,
            enc_outputs_coord=topk_coords,
            dn_meta=dn_meta) if self.training else dict() # TODO 这需要验证一下topk_score用来干嘛？是相当于预测框的类别预测结果计算loss么
        return decoder_inputs_dict, head_inputs_dict

    def forward_decoder(self,
                        query: Tensor,
                        memory: Tensor,
                        memory_mask: Tensor,
                        reference_points: Tensor,
                        spatial_shapes: Tensor,
                        level_start_index: Tensor,
                        valid_ratios: Tensor,
                        dn_mask: Optional[Tensor] = None) -> Dict:
        """Forward with Transformer decoder.

        The forward procedure of the transformer is defined as:
        'pre_transformer' -> 'encoder' -> 'pre_decoder' -> 'decoder'
        More details can be found at `TransformerDetector.forward_transformer`
        in `mmdet/detector/base_detr.py`.

        Args:
            query (Tensor): The queries of decoder inputs, has shape
                (bs, num_queries_total, dim), where `num_queries_total` is the
                sum of `num_denoising_queries` and `num_matching_queries` when
                `self.training` is `True`, else `num_matching_queries`.
            memory (Tensor): The output embeddings of the Transformer encoder,
                has shape (bs, num_feat_points, dim).
            memory_mask (Tensor): ByteTensor, the padding mask of the memory,
                has shape (bs, num_feat_points).
            reference_points (Tensor): The initial reference, has shape
                (bs, num_queries_total, 4) with the last dimension arranged as
                (cx, cy, w, h).
            spatial_shapes (Tensor): Spatial shapes of features in all levels,
                has shape (num_levels, 2), last dimension represents (h, w).
            level_start_index (Tensor): The start index of each level.
                A tensor has shape (num_levels, ) and can be represented
                as [0, h_0*w_0, h_0*w_0+h_1*w_1, ...].
            valid_ratios (Tensor): The ratios of the valid width and the valid
                height relative to the width and the height of features in all
                levels, has shape (bs, num_levels, 2).
            dn_mask (Tensor, optional): The attention mask to prevent
                information leakage from different denoising groups and
                matching parts, will be used as `self_attn_mask` of the
                `self.decoder`, has shape (num_queries_total,
                num_queries_total).
                It is `None` when `self.training` is `False`.

        Returns:
            dict: The dictionary of decoder outputs, which includes the
            `hidden_states` of the decoder output and `references` including
            the initial and intermediate reference_points.
        """
        inter_states, references = self.decoder(
            query=query,
            value=memory,
            key_padding_mask=memory_mask,
            self_attn_mask=dn_mask,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            reg_branches=self.bbox_head.reg_branches)

        if len(query) == self.num_queries:
            # NOTE: This is to make sure label_embeding can be involved to
            # produce loss even if there is no denoising query (no ground truth
            # target in this GPU), otherwise, this will raise runtime error in
            # distributed training.
            inter_states[0] += \
                self.dn_query_generator.label_embedding.weight[0, 0] * 0.0

        decoder_outputs_dict = dict(
            hidden_states=inter_states, references=list(references))
        return decoder_outputs_dict
