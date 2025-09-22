# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from mmdet.registry import MODELS
from mmdet.structures import SampleList

# Reuse the previous head as a base to avoid duplicating logic
from .dinov3_head_infoNCE2 import DINOHeadv3INFO


class InfoNCENPair(nn.Module):
    """N-pair/InfoNCE variant using intra-class positives (excluding self)
    and cross-class negatives for each anchor.

    Shapes:
      - embedded: [B, M, C] with M = k * n, where k = #classes, n = #queries per class
    """

    def __init__(self, metric: str = 'cos', reduction: str = 'mean',
                 num_queries: int = 30, cls_weight=None):
        super().__init__()
        self.metric = metric
        self.reduction = reduction
        self.num_queries = num_queries
        self.cls_weight = cls_weight

    @staticmethod
    def _create_inter_class_mask(size: int, class_num: int, device) -> torch.Tensor:
        """Mask True for inter-class positions, False for intra-class blocks."""
        mask = torch.ones((size, size), dtype=torch.bool, device=device)
        block = size // class_num
        for i in range(0, size, block):
            if (i + block) <= size:
                mask[i:i + block, i:i + block] = False
        return mask

    def forward(self, embedded: Tensor, class_num: int, temperature: float = 1.0) -> Tensor:
        B, M, C = embedded.size()
        if self.metric != 'cos':
            raise NotImplementedError

        # Derive k (#classes) and n (#queries per class)
        k = class_num
        n = self.num_queries // (self.cls_weight.size(0) if self.cls_weight is not None else k)

        # [B, k, n, C]
        content_queries = embedded.view(B, k, n, C)

        # Intra-class similarities per class, excluding self for positives
        # [B, k, n, n]
        positive_logits = torch.einsum('bknc,bkNc->bknN', content_queries, content_queries)

        # Build negatives: all cross-class pairs for each anchor
        # [B, k*n, C]
        content_queries_flat = content_queries.view(B, k * n, C)
        # [B, k*n, k*n]
        all_logits = torch.einsum('bik,bjk->bij', content_queries_flat, content_queries_flat)

        # Mask intra-class entries out of negatives
        inter_mask = self._create_inter_class_mask(k * n, k, all_logits.device).unsqueeze(0).expand(B, -1, -1)
        neg_logits = all_logits.masked_fill(~inter_mask, float('-inf'))

        # Select a positive for each anchor within the same class (exclude self)
        eye = torch.eye(n, dtype=torch.bool, device=embedded.device).unsqueeze(0).unsqueeze(0)  # [1,1,n,n]
        positive_logits_no_self = positive_logits.masked_fill(eye, float('-inf'))
        positive_selected, _ = positive_logits_no_self.max(dim=-1, keepdim=True)  # [B, k, n, 1]

        # Arrange logits: [pos | cross-class negatives]
        logits = torch.cat([
            positive_selected.view(B, k, n, 1),
            neg_logits.view(B, k, n, -1)
        ], dim=-1)

        logits = logits / temperature
        labels = torch.zeros(B, k, n, device=embedded.device, dtype=torch.long)
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), labels.view(-1))

        if self.reduction == 'mean':
            return loss
        elif self.reduction == 'sum':
            return loss * logits.numel() / logits.shape[-1]
        else:
            return loss


@MODELS.register_module()
class DINOHeadv3INFO3(DINOHeadv3INFO):
    """DINO head variant that uses the N-pair InfoNCE for query features."""

    def loss(self, hidden_states: Tensor, references: List[Tensor],
             enc_outputs_class: Tensor, enc_outputs_coord: Tensor,
             batch_data_samples: SampleList, dn_meta: Dict[str, int]) -> dict:

        batch_gt_instances = []
        batch_img_metas = []
        for data_sample in batch_data_samples:
            batch_img_metas.append(data_sample.metainfo)
            batch_gt_instances.append(data_sample.gt_instances)

        # decoder predictions
        outs = self(hidden_states, references)
        loss_inputs = outs + (enc_outputs_class, enc_outputs_coord,
                              batch_gt_instances, batch_img_metas, dn_meta)
        losses = self.loss_by_feat(*loss_inputs)

        # Additional N-pair loss on content queries from selected decoder layers
        class_num = self.num_classes
        indices_list = [0]
        queries_batch = torch.cat([hidden_states[i, :, -self.num_queries:, :] for i in indices_list], dim=0)

        npair = InfoNCENPair(num_queries=self.num_queries, cls_weight=self.cls_branches[-1].weight)
        info_loss = npair(queries_batch, class_num, temperature=1.0)
        losses['info_loss'] = info_loss
        return losses



