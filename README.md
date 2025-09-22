# **CSPCL: Category Semantic Prior Contrastive Learning for Deformable DETR-Based Prohibited Item Detectors**

**Accepted by NeurIPS2025** 

TODO list
- bib 
- 论文链接！！！！！

## Abstract
Prohibited item detection based on X-ray images is one of the most effective security inspection methods. However, the foreground-background feature coupling caused by the overlapping phenomenon specific to X-ray images makes general detectors designed for natural images perform poorly. To address this issue, we propose a Category Semantic Prior Contrastive Learning (CSPCL) mechanism, which aligns the class prototypes perceived by the classifier with the content queries to correct and supplement the missing semantic information responsible for classification, thereby enhancing the model sensitivity to foreground features.
To achieve this alignment, we design a specific contrastive loss, CSP loss, which includes Intra-Class Truncated Attraction (ITA) loss and Inter-Class Adaptive Repulsion (IAR) loss, and outperforms classic contrastive losses. Specifically, ITA loss leverages class prototypes to attract intra-class category-specific content queries while preserving necessary distinctiveness. IAR loss utilizes class prototypes to adaptively repel inter-class category-specific content queries based on the similarity between class prototypes, helping disentangle features of similar categories.
CSPCL is general and can be easily integrated into Deformable DETR-based models. Extensive experiments on the PIXray, OPIXray, PIDray, and CLCXray datasets demonstrate that CSPCL significantly enhances the performance of various state-of-the-art models without increasing inference complexity.

![architecture.jpg](./assets/overall-architecture.png)
## User Guide
想要运行CSPCL赋能的模型只需要运行tools/train_CSPCL.py
包括DINO，Deformable DETR，AO-DETR，C-DINO，C-Deformable DETR，C-AO-DETR


DINO和其他Deformable DETR-based variants可以参考train_ao-detr.py中的注释！

PIXray，OPIXray，HIXray数据集都可以运行，只需要更换config文件即可

## 模型权重下载

- 链接:
- [AO-DETR_r50_PIXray_320(AP=65.6) 训练好的权重（Google Drive）](https://drive.google.com/file/d/1zmkMCqTZ4BqtqH1RBSpdhnK6x0DDRExk/view?usp=sharing)
- [C_DINO_r50_pixray_320.pth(AP=67.5) 训练好的权重（Google Drive）](https://drive.google.com/file/d/1irYm9RDbGkGDgoXG8iswZQQgBO-D3RMs/view?usp=sharing)
- [C-AO-DETR_r50_opixray_320.pth(AP=78.5) 训练好的权重（Google Drive）](https://drive.google.com/file/d/1axpx_OeQixIMecrUzIBwG3Nom87RC50m/view?usp=sharing)
- [C-AO-DETR_swin-l_pidray_512.pth(AP=82.2) 训练好的权重（Google Drive）](https://drive.google.com/file/d/1AWkDHuLmVoBVx-0U3U8tDIwWJ_lAEaau/view?usp=drive_link)
- 适用版本: 与下方 Requirements 中的 Python/PyTorch/MMDetection 版本一致
- 用途: 复现实验主要结果或作为微调初始化权重
使用方法:
- 将权重文件下载到本地任意路径（例如 `checkpoints/aodetr.pth`）
- 在对应的配置文件中设置 `load_from = "你的/权重/文件路径.pth"`，或在命令行通过 `--cfg-options load_from=你的/权重/文件路径.pth` 进行覆盖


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
