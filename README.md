# **CSPCL: Category Semantic Prior Contrastive Learning for Deformable DETR-Based Prohibited Item Detectors**

**Accepted by NeurIPS2025** 

[[NeurIPS Poster]](https://neurips.cc/virtual/2025/loc/san-diego/poster/117131)
[[Proceedings]](https://papers.nips.cc/paper_files/paper/2025/hash/cfbce54e59addd97bf555fc31be7e4ec-Abstract-Conference.html)
[[arXiv]](https://arxiv.org/abs/2501.16665)
[[知乎讲解]](https://zhuanlan.zhihu.com/p/1953845422834556935)



## Abstract
Prohibited item detection based on X-ray images is one of the most effective security inspection methods. However, the foreground-background feature coupling caused by the overlapping phenomenon specific to X-ray images makes general detectors designed for natural images perform poorly. To address this issue, we propose a Category Semantic Prior Contrastive Learning (CSPCL) mechanism, which aligns the class prototypes perceived by the classifier with the content queries to correct and supplement the missing semantic information responsible for classification, thereby enhancing the model sensitivity to foreground features.
To achieve this alignment, we design a specific contrastive loss, CSP loss, which includes Intra-Class Truncated Attraction (ITA) loss and Inter-Class Adaptive Repulsion (IAR) loss, and outperforms classic contrastive losses. Specifically, ITA loss leverages class prototypes to attract intra-class category-specific content queries while preserving necessary distinctiveness. IAR loss utilizes class prototypes to adaptively repel inter-class category-specific content queries based on the similarity between class prototypes, helping disentangle features of similar categories.
CSPCL is general and can be easily integrated into Deformable DETR-based models. Extensive experiments on the PIXray, OPIXray, PIDray, and CLCXray datasets demonstrate that CSPCL significantly enhances the performance of various state-of-the-art models without increasing inference complexity.

![architecture.jpg](./assets/overall-architecture.png)
## User Guide
CSPCL can be trained and evaluated with the standard MMDetection 3.x workflow. In this codebase, some historical files still use the name `MMCLv2`; it refers to the CSPCL mechanism proposed in this paper.

### 1. Prepare environment

Install the environment following the `Requirements` section first, then install this repository in editable mode:

```bash
conda activate CSPCL
pip install -v -e .
```

### 2. Prepare datasets

The dataset root is defined in the dataset config files under `configs/_base_/datasets/`. Before training, modify the corresponding `data_root` to your local dataset path.

| Dataset | Config file | Expected annotation format |
| --- | --- | --- |
| PIXray | `configs/_base_/datasets/pixray_detection.py` | COCO |
| OPIXray | `configs/_base_/datasets/opixray_detection.py` | VOC |
| PIDray | `configs/_base_/datasets/pidray_detection.py` | COCO |
| CLCXray | `configs/_base_/datasets/clcxray_detection.py` | COCO |

Recommended directory layouts:

```text
PIXray_coco/
  annotations/
    pixray_train.json
    pixray_test.json
  train/
  test/

OPIXray_voc/
  VOC2007/
    Annotations/
    JPEGImages/
    ImageSets/
      Main/
        train.txt
        test.txt

PIDray/
  pidray/
    annotations/
      xray_train.json
      xray_test_easy.json
      xray_test_hard.json
      xray_test_hidden.json
    train/
    easy/
    hard/
    hidden/

CLCXray/
  CLCXray/
    annotations/
      instances_train2017.json
      instances_test2017.json
    train2017/
    test2017/
```

For PIDray, the default evaluation split is `easy`. To evaluate `hard` or `hidden`, change `ann_file`, `data_prefix`, and `val_evaluator.ann_file` in `configs/_base_/datasets/pidray_detection.py`.

### 3. Choose a config

Main CSPCL configs are placed in `configs/MMCLv2/`.

| Model | PIXray | OPIXray | PIDray | CLCXray |
| --- | --- | --- | --- | --- |
| C-DINO R50 | `MMCLv2-4scale_r50_8xb2-12e_pixray.py` | `MMCLv2-4scale_r50_8xb2-12e_opixray.py` | `MMCLv2-4scale_r50_8xb2-12e_pidray.py` | - |
| C-DINO Swin-L | `MMCLv2_swinl_pixray.py` | `MMCLv2_swinl_opixray.py` | - | - |
| C-AO-DETR R50 | `AO-DETR_r50_mmclv2_pixray.py` | `AO-DETR_r50_mmclv2_opixray.py` | `AO-DETR_r50_mmclv2_pidray_finetune_512.py` | `AO-DETR_r50_mmclv2_clcxray_finetune_512.py` |
| C-AO-DETR Swin-L | `AO-DETR_swinl_mmclv2_pixray.py` | `AO-DETR_swinl_mmclv2_opixray.py` | `AO-DETR_swinl_mmclv2_pidray_finetune_512.py` | `AO-DETR_swinl_mmclv2_clcxray_finetune_512.py` |

Deformable DETR + CSPCL configs are under `configs/deformable_detr/`, for example:

```text
configs/deformable_detr/deformable-detr_r50_16xb2-50e_pixray+MMCLv2.py
configs/deformable_detr/deformable-detr_r50_16xb2-50e_opixray+MMCLv2.py
```

### 4. Train

Single GPU:

```bash
python tools/train_CSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --work-dir work_dirs/c_dino_r50_pixray
```

Multi-GPU:

```bash
torchrun --nproc_per_node=8 tools/train_CSPCL.py \
  --launcher pytorch \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --work-dir work_dirs/c_dino_r50_pixray
```

Train with AMP:

```bash
python tools/train_CSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --work-dir work_dirs/c_dino_r50_pixray \
  --amp
```

Resume training:

```bash
python tools/train_CSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --work-dir work_dirs/c_dino_r50_pixray \
  --resume auto
```

Load a pretrained checkpoint or a released model:

```bash
python tools/train_CSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --work-dir work_dirs/c_dino_r50_pixray \
  --cfg-options load_from=checkpoints/your_pretrained_model.pth
```

### 5. Test

Evaluate a checkpoint:

```bash
python tools/testCSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --checkpoint work_dirs/c_dino_r50_pixray/best_coco_bbox_mAP_epoch_12.pth
```

Save visualization results:

```bash
python tools/testCSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --checkpoint work_dirs/c_dino_r50_pixray/best_coco_bbox_mAP_epoch_12.pth \
  --show-dir work_dirs/c_dino_r50_pixray/vis
```

Dump predictions for offline analysis:

```bash
python tools/testCSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --checkpoint work_dirs/c_dino_r50_pixray/best_coco_bbox_mAP_epoch_12.pth \
  --out work_dirs/c_dino_r50_pixray/predictions.pkl
```

### 6. Notes for AO-DETR variants

For AO-DETR-based CSPCL configs, use the `AODETRHeadv4` configs in `configs/MMCLv2/`. If you encounter a `CdnQueryGenerator` or transformer-decoder mismatch, check `mmdet/models/layers/transformer/__init__.py`: the default import uses `dino_layers`; AO-DETR experiments in this repository may require switching the import to `dinov2_six_layers_average` as noted in `tools/train_CSPCL.py`.

For normal DINO/C-DINO configs, keep the default `dino_layers` import.

## Model Zoo

Pretrained and trained checkpoints are provided for reproducing the main results or initializing fine-tuning.

| Checkpoint | AP | Download |
| --- | --- | --- |
| AO-DETR R50 on PIXray, 320 input size | 65.6 | [Google Drive](https://drive.google.com/file/d/1zmkMCqTZ4BqtqH1RBSpdhnK6x0DDRExk/view?usp=sharing) |
| C-DINO R50 on PIXray, 320 input size | 67.5 | [Google Drive](https://drive.google.com/file/d/1irYm9RDbGkGDgoXG8iswZQQgBO-D3RMs/view?usp=sharing) |
| C-AO-DETR R50 on OPIXray, 320 input size | 78.5 | [Google Drive](https://drive.google.com/file/d/1axpx_OeQixIMecrUzIBwG3Nom87RC50m/view?usp=sharing) |
| C-AO-DETR Swin-L on PIDray, 512 input size | 82.2 | [Google Drive](https://drive.google.com/file/d/1AWkDHuLmVoBVx-0U3U8tDIwWJ_lAEaau/view?usp=drive_link) |

These checkpoints are intended to be used with the Python, PyTorch, MMDetection, MMCV, and MMEngine versions listed in the `Requirements` section.

Usage:

1. Download the checkpoint to any local path, for example `checkpoints/aodetr.pth`.
2. Set `load_from = "path/to/your/checkpoint.pth"` in the corresponding config file, or override it from the command line:

```bash
python tools/train_CSPCL.py \
  --config configs/MMCLv2/MMCLv2-4scale_r50_8xb2-12e_pixray.py \
  --work-dir work_dirs/c_dino_r50_pixray \
  --cfg-options load_from=checkpoints/your_checkpoint.pth
```

## Bibtex
If you find this work helpful, please consider citing:

```bibtex
@inproceedings{NEURIPS2025_cfbce54e,
 author = {Li, Mingyuan and Jia, Tong and Wang, Hao and Ma, Bowen and Luhui and Guo, Shiyi and Cai, Da and Chen, Dongyue},
 booktitle = {Advances in Neural Information Processing Systems},
 editor = {D. Belgrave and C. Zhang and H. Lin and R. Pascanu and P. Koniusz and M. Ghassemi and N. Chen},
 pages = {141729--141750},
 publisher = {Curran Associates, Inc.},
 title = {CSPCL: Category Semantic Prior Contrastive Learning for Deformable DETR-Based Prohibited Item Detectors},
 url = {https://proceedings.neurips.cc/paper_files/paper/2025/file/cfbce54e59addd97bf555fc31be7e4ec-Paper-Conference.pdf},
 volume = {38},
 year = {2025}
}
```
## 🎉️🎉️🎉️相关工作致谢

[[Paper]](https://ieeexplore.ieee.org/document/10746383/)
[[TNNLS24]AO-DETR: 针对X射线图像违禁品检测的抗重叠DETR - 知乎](https://zhuanlan.zhihu.com/p/5403273899))

**其他相关工作的论文《### [AO-DETR: Anti-Overlapping DETR for X-Ray Prohibited Items Detection](https://ieeexplore.ieee.org/document/10746383/)》已经录用在TNNLS期刊上，目前处于Early Access状态！！！
如果我的工作对您有帮助的话，欢迎使用以下BibTex进行引用：**

```
@article{ WOS:001351423100001, 
Author = {Li, Mingyuan and Jia, Tong and Wang, Hao and Ma, Bowen and Lu, Hui and Lin, Shuyang and Cai, Da and Chen, Dongyue}, 
Title = {AO-DETR: Anti-Overlapping DETR for X-Ray Prohibited Items Detection}, Journal = {IEEE TRANSACTIONS ON NEURAL NETWORKS AND LEARNING SYSTEMS}, 
Year = {2024}, Month = {2024 NOV 6}, DOI = {10.1109/TNNLS.2024.3487833}, EarlyAccessDate = {NOV 2024}, ISSN = {2162-237X}, EISSN = {2162-2388},
}
```


[comment]: <> (![architecture.jpg]&#40;./assets/1733723772081-architecture.jpg&#41;)

🚀️ 🚀️ 🚀️ PIXray Dataset Download

**PIXray in COCO format 独家链接！！！**

由于原版PIXray数据集的格式并不规范，无法直接使用在主流代码库。因此，我整理了一份coco格式的PIXray数据集，可以通过连接下载[PIXray_coco](https://drive.google.com/drive/folders/1jkLaB1YVMaxDZ6Qv84ad5zHIXd80thAr?usp=sharing)
I have put together a copy of the PIXray dataset in coco format, which can be downloaded via connection[PIXray_coco](https://drive.google.com/drive/folders/1jkLaB1YVMaxDZ6Qv84ad5zHIXd80thAr?usp=sharing)

## **Requirements！**

```python
python 3.9.17
pytorch 1.13.1
mmdet 3.1.0
mmcv 2.0.1
```
```angular2html
environment
conda create -n CSPCL python=3.9
conda activate CSPCL
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia
cd xxx
git clone our project
cd CSPCL
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.0"
pip install -v -e .
```
安装教程参见[mmdetection官网教程3.1.0版本](https://mmdetection.readthedocs.io/en/v3.1.0/get_started.html)
