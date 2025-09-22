# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import logging
import os
import os.path as osp

from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from mmdet.utils import setup_cache_size_limit_of_dynamo

# MMCLv2 就是CSPCL机制
# 默认的调用DINO的head，当使用AO-DETR的时候：
# 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
# 跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
# DINO的config默认调用DINO head。AO-DETR的config默认调用AO-DETR的head。MMCLv2指的是DINO+CSPCL。
def parse_args():
    parser = argparse.ArgumentParser(description='Train a detector')

    # dino r50 MMCLv2 pixray （C-DINO）
    parser.add_argument('--config', default='../configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py', help='train config file path')
    parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # deformable-detr r50 pixray + mmclv2
    # parser.add_argument('--config', default='../configs/deformable_detr/deformable-detr_r50_16xb2-50e_pixray+MMCLv2.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # dino swin-l MMCLv2 pixray
    # parser.add_argument('--config', default='../configs/MMCLv2/MMCLv2_swinl_pixray.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # AO-detr r50 MMCLv2 pixray todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_r50_mmclv2_pixray.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # AO-detr swin-l MMCLv2 pixray
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_swinl_mmclv2_pixray.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # dino r50 MMCLv2 opixray
    # parser.add_argument('--config', default='../configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_opixray.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # dino r50  opixray
    # parser.add_argument('--config', default='../configs/MMCLv2/DINO-4scale_r50_8xb2-12e_opixray.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # dino swin-l MMCLv2 opixray
    # parser.add_argument('--config', default='../configs/MMCLv2/MMCLv2_swinl_opixray.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # deformable-detr r50 opixray + mmclv2
    # parser.add_argument('--config', default='../configs/deformable_detr/deformable-detr_r50_16xb2-50e_opixray+MMCLv2.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr r50 MMCLv2 opixray  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_r50_mmclv2_opixray.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # # AO-detr swin-l MMCLv2 opixray
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_swinl_mmclv2_opixray.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')



    # mmcl 需要将config中的head调整成headv3；用于测试head3infoNCE 和N-pair loss好不好用。即MMCL模型的泛化性。比较MMCL和其他对比损失。
    # parser.add_argument('--config', default='../configs/dino/dino-4scale_r50_8xb2-12e_pixray_mine.py', help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')



    # todo 补充实验
    # pidray 12类别
    # dino r50  pidray
    # parser.add_argument('--config', default='../configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pidray.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr r50 MMCLv2 pidray 冲sota  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_r50_mmclv2_pidray_finetune_640.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr swinl MMCLv2 pidray 冲sota  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_swinl_mmclv2_pidray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr swinl MMCLv2 CLCXray 冲sota  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_swinl_mmclv2_clcxray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr r50 MMCLv2 CLCXray 冲sota  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_r50_mmclv2_clcxray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')



    # AO-detr swinl pidray baseline  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/dino/AO-DETR_swinl_pidray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    # # AO-detr r50 pidray baseline  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    # #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/dino/AO-DETR_r50_pidray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr r50 pidray CSPCL fine-tune 512 14e  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #     #                                跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_r50_mmclv2_pidray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # AO-detr r50 clcxray CSPCL fine-tune 512 14e  todo 跑之前需要將 transformer/init.py中# from .dino_layers 改成from .dinov2_six_layers_average import CdnQueryGenerator,
    #                                                   （已经改回）跑之後需要將 transformer/init.py中# from .dinov2_six_layers_average 改成from .dino_layers import CdnQueryGenerator,
    # parser.add_argument('--config', default='../configs/MMCLv2/AO-DETR_r50_mmclv2_clcxray_finetune_512.py',
    #                     help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')


    # todo 25/8/15 试试pidray上cspcl对dino的改进效果。
    parser.add_argument('--config', default='../configs/MMCLv2/C-DINO_r50_pidray_test100.py',
                        help='train config file path')
    # parser.add_argument('--work-dir', default='xxx', help='the dir to save logs and models')

    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        # default=True,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='enable automatically scaling LR.')
    parser.add_argument(
        '--resume',
        nargs='?',
        type=str,
        const='auto',
        help='If specify checkpoint path, resume from it, while if not '
        'specify, try to auto resume from the latest checkpoint '
        'in the work directory.')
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
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()

    # Reduce the number of repeated compilations and improve
    # training speed.
    setup_cache_size_limit_of_dynamo()

    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # enable automatic-mixed-precision training
    if args.amp is True:
        optim_wrapper = cfg.optim_wrapper.type
        if optim_wrapper == 'AmpOptimWrapper':
            print_log(
                'AMP training is already enabled in your config.',
                logger='current',
                level=logging.WARNING)
        else:
            assert optim_wrapper == 'OptimWrapper', (
                '`--amp` is only supported when the optimizer wrapper type is '
                f'`OptimWrapper` but got {optim_wrapper}.')
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

    # enable automatically scaling LR
    if args.auto_scale_lr:
        if 'auto_scale_lr' in cfg and \
                'enable' in cfg.auto_scale_lr and \
                'base_batch_size' in cfg.auto_scale_lr:
            cfg.auto_scale_lr.enable = True
        else:
            raise RuntimeError('Can not find "auto_scale_lr" or '
                               '"auto_scale_lr.enable" or '
                               '"auto_scale_lr.base_batch_size" in your'
                               ' configuration file.')

    # resume is determined in this priority: resume from > auto_resume
    if args.resume == 'auto':
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume

    # build the runner from config
    if 'runner_type' not in cfg:
        # build the default runner
        runner = Runner.from_cfg(cfg)
    else:
        # build customized runner from the registry
        # if 'runner_type' is set in the cfg
        runner = RUNNERS.build(cfg)

    # start training
    runner.train()


if __name__ == '__main__':
    main()
