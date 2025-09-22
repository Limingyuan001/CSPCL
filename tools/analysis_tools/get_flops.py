# Copyright (c) OpenMMLab. All rights reserved.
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
# done 注意由于flops计算的时候是计算model.forward，因此需要核实新增模块是否处于forward函数中而不是predict函数中。

def parse_args():
    parser = argparse.ArgumentParser(description='Get a detector flops')
    # parser.add_argument('config', help='train config file path')
    # dino r50 320,320 keep redio= false Flops: 26.891G Params: 58.376M
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\dino-4scale_r50_8xb2-12e_pixray_mine68.py', help='train config file path')

    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\dino-5scale_swin-l_8xb2-12e_coco_mine68.py', help='train config file path')

    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\deformable_detr\deformable-detr_r50_16xb2-50e_pixray.py', help='train config file path')

    # todo 测试flops的时候需要令pixray_detection.py中的keep radio=False, 测完还得改回来
    # freq dino r50 零层72.191M 26.820G 一层73.557M 30.791G  两层74.922M 34.762G 三层76.288M 38.732G
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\Fre_DINO_r50_pixray.py', help='train config file path')

    # # freq dino swinl 229.0+1.366=230.366M 3.971x(8525÷2125)=15.93 GFLOPs+156=171.93GFlOPs
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\Fre_DINO_swin-l_pixray.py', help='train config file path')

    # # base cascade mask r50 FPS=44.4 Params: 77.075M Flops: 1.569T (160, 320)   77.075M 1.611T (320, 320)
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\cascade_rcnn\freq_cascade-mask-rcnn_r50_fpn_1x_pixray_instance.py', help='train config file path')
    # # freq cascade mask r50 FPS=22.2 Params: 77.075+1.366=78.21M Flops: 1611+3.971*（6400/2125）= 1,622.96G (320, 320)
    # done 实测结果78.44M 1.27T
    # todo base  77.075M 1.611T (320, 320)
    # todo freq 78.44M 1.372T
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\cascade_rcnn\freq_cascade-mask-rcnn_r50_fpn_1x_pixray_instance.py', help='train config file path')

    # # freq cascade 目标检测 r50 FPS 35.7 69.19+1.366=70.356M FLOPs 60.992+3.971*（6400/2125）=72.958G (320, 320)
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\cascade_rcnn\freq_cascade-rcnn_r50_fpn_1x_RLP.py', help='train config file path')

    # # base cascade 目标检测 r50 FPS 38.46 69.195M 60.992G (320, 320)
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\cascade_rcnn\cascade-rcnn_r50_fpn_1x_RLP.py', help='train config file path')


    # freq solov2 r50 FPS=24 Params: 46.293M Flops: 78.926G (160, 320) 46.293M 86.366G (320, 320)
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\solov2\solov2_r50_fpn_1x_pixray_instance.py', help='train config file path')

    # freq solo r50 FPS=38.1 Params: 36.151M 51.227G (320, 320)
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\solo\solo_r50_fpn_1x_pixray_instance.py', help='train config file path')

    # mask instance base x101 FPS 50 0.107G 0.11T(320, 320)
    # mask instance base x101 FPS 26 107.31+1.366=109.476 110+11.959=111.96G(320, 320)
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\mask_rcnn\mask-rcnn_x101-32x8d_fpn_1x_pixray_instance.py', help='train config file path')
    # done 0.109G 0.137T
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\mask_rcnn\freq_mask-rcnn_x101-32x8d_fpn_1x_pixray_instance.py', help='train config file path')

    # mask2former instance base r50 FPS 12 0.176G=176.11G 26.789G (320, 320)
    # mask2former instance freq r50 FPS 11 176.11+1.366=177.47 26.789+3.971=271.86
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\mask2former\mask2former_r50_8xb2-lsj-50e_pixray.py', help='train config file path')

    # condinst instance base r50 FPS 23 34.014M 33.599G
    # parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\condinst\condinst_r50_fpn_ms-poly-24k_pixray_instance.py', help='train config file path')

    # mmclv2 dino swinl 512
    parser.add_argument('--config',default=r'D:\Projects\DINO_mmdet3\mmdetection\configs\dino\dino-5scale_swin-l_8xb2-12e_pixray_mine_q900.py', help='train config file path')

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


def inference(args, logger):
    if str(torch.__version__) < '1.12':
        logger.warning(
            'Some config files, such as configs/yolact and configs/detectors,'
            'may have compatibility issues with torch.jit when torch<1.12. '
            'If you want to calculate flops for these models, '
            'please make sure your pytorch version is >=1.12.')

    config_name = Path(args.config)
    if not config_name.exists():
        logger.error(f'{config_name} not found.')

    cfg = Config.fromfile(args.config)
    cfg.val_dataloader.batch_size = 1
    cfg.work_dir = tempfile.TemporaryDirectory().name

    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    init_default_scope(cfg.get('default_scope', 'mmdet'))

    # TODO: The following usage is temporary and not safe
    # use hard code to convert mmSyncBN to SyncBN. This is a known
    # bug in mmengine, mmSyncBN requires a distributed environment，
    # this question involves models like configs/strong_baselines
    if hasattr(cfg, 'head_norm_cfg'):
        cfg['head_norm_cfg'] = dict(type='SyncBN', requires_grad=True)
        cfg['model']['roi_head']['bbox_head']['norm_cfg'] = dict(
            type='SyncBN', requires_grad=True)
        cfg['model']['roi_head']['mask_head']['norm_cfg'] = dict(
            type='SyncBN', requires_grad=True)

    result = {}
    avg_flops = []
    data_loader = Runner.build_dataloader(cfg.val_dataloader)
    model = MODELS.build(cfg.model)

    # from calflops import calculate_flops
    # imageshape = (1, 3, 640, 640)
    # flops1, macs1, params1 = calculate_flops(model=model, input_shape=imageshape, output_as_string=True,
    #                                          output_precision=4, print_detailed=False)
    # total = sum([param.nelement() for param in model.parameters()])
    # input = torch.randn(1, 3, 320, 320) ### ？
    # Flops, params = profile(model, inputs=(input,)) # macs
    # print('Flops: % .4fG'%(Flops / 1000000000))# 计算量
    # print('params参数量: % .4fM'% (params / 1000000)) #参数量：等价与上面的summary输出的Total params值
    if torch.cuda.is_available():
        model = model.cuda()
    model = revert_sync_batchnorm(model)
    model.eval()
    _forward = model.forward

    for idx, data_batch in enumerate(data_loader):
        if idx == args.num_images:
            break
        data = model.data_preprocessor(data_batch)
        result['ori_shape'] = data['data_samples'][0].ori_shape
        result['pad_shape'] = data['data_samples'][0].pad_shape
        if hasattr(data['data_samples'][0], 'batch_input_shape'):
            result['pad_shape'] = data['data_samples'][0].batch_input_shape
        model.forward = partial(_forward, data_samples=data['data_samples'])
        outputs = get_model_complexity_info(
            model,
            None,
            inputs=data['inputs'],
            show_table=False,
            show_arch=False)
        avg_flops.append(outputs['flops'])
        params = outputs['params']
        result['compute_type'] = 'dataloader: load a picture from the dataset'
    del data_loader

    mean_flops = _format_size(int(np.average(avg_flops)))
    params = _format_size(params)
    result['flops'] = mean_flops
    result['params'] = params

    return result


def main():
    args = parse_args()
    logger = MMLogger.get_instance(name='MMLogger')
    result = inference(args, logger)
    split_line = '=' * 30
    ori_shape = result['ori_shape']
    pad_shape = result['pad_shape']
    flops = result['flops']
    params = result['params']
    compute_type = result['compute_type']

    if pad_shape != ori_shape:
        print(f'{split_line}\nUse size divisor set input shape '
              f'from {ori_shape} to {pad_shape}')
    print(f'{split_line}\nCompute type: {compute_type}\n'
          f'Input shape: {pad_shape}\nFlops: {flops}\n'
          f'Params: {params}\n{split_line}')
    print('!!!Please be cautious if you use the results in papers. '
          'You may need to check if all ops are supported and verify '
          'that the flops computation is correct.')


if __name__ == '__main__':
    main()
