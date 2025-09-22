import torch
import torch.nn.functional as F


# 定义一个生成高斯核的函数
def create_gaussian_kernel(channels, kernel_size, sigma):
    # 创建一维高斯核
    x = torch.arange(kernel_size).float() - (kernel_size - 1) / 2
    gauss_1d = torch.exp(-(x ** 2) / (2 * sigma ** 2))
    gauss_1d = gauss_1d / gauss_1d.sum()  # 归一化

    # 创建二维高斯核
    gauss_2d = gauss_1d[:, None] @ gauss_1d[None, :]
    gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)  # 调整为 [1, 1, kernel_size, kernel_size]

    # 扩展到所有通道
    return gauss_2d.repeat(channels, 1, 1, 1)


# 高斯滤波函数
def apply_gaussian_filter_pytorch(features, kernel_size=5, sigma=1.0):
    filtered_feats = []
    for feat in features:
        # 获取特征的通道数
        channels = feat.shape[1]

        # 创建高斯核
        gauss_kernel = create_gaussian_kernel(channels, kernel_size, sigma).to(feat.device)

        # 对每个图像特征进行卷积
        filtered_feat = F.conv2d(feat, gauss_kernel, padding=kernel_size // 2, groups=channels)
        # filtered_feat = F.conv2d(feat, gauss_kernel, padding=kernel_size // 2, groups=channels, padding_mode='replicate')

        filtered_feats.append(filtered_feat)

    return tuple(filtered_feats)

# done 去除黑边的版本
def apply_gaussian_filter_to_image(features, kernel_size=3, sigma=1):
    # 生成高斯核
    def gaussian_kernel(kernel_size, sigma):
        x = torch.arange(kernel_size) - kernel_size // 2
        kernel_1d = torch.exp(-0.5 * (x / sigma)**2)
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        return kernel_2d
    filtered_feats = []
    for feat in features:
        kernel = gaussian_kernel(kernel_size, sigma)
        kernel = kernel.to(feat.device).unsqueeze(0).unsqueeze(0)
        # 为每个通道扩展卷积核
        in_channels = feat.shape[1]  # 输入图像的通道数
        kernel = kernel.expand(in_channels, 1, kernel_size, kernel_size)
        # 边缘填充
        padding = kernel_size // 2
        image_padded = F.pad(feat, (padding, padding, padding, padding), mode='reflect')

        # 应用卷积
        filtered_feat = F.conv2d(image_padded, kernel, groups=in_channels)
        filtered_feats.append(filtered_feat)
    # return filtered_image.squeeze(0)  # 移除批次维度
    return tuple(filtered_feats)  # 移除批次维度


import torch
import torch.nn.functional as F
import cv2
import numpy as np

#done cv2版本
def apply_gaussian_filter_to_image_cv2(features, kernel_size=3, sigma=1):
    filtered_feats = []

    for feat in features:
        # 将 PyTorch tensor 转换为 NumPy 数组，使用 detach() 以避免梯度计算
        feat_np = feat.detach().cpu().numpy()  # 这里修改为使用 detach()

        # 遍历每个通道进行高斯模糊
        filtered_channels = []
        for c in range(feat_np.shape[0]):  # feat_np 有形状 (C, H, W)
            channel = feat_np[c]  # 提取单个通道
            # 使用 OpenCV 的高斯滤波器
            filtered_channel = cv2.GaussianBlur(channel, (kernel_size, kernel_size), sigma)
            filtered_channels.append(filtered_channel)

        # 将过滤后的通道合并，并转换回 PyTorch tensor
        filtered_feat_np = np.stack(filtered_channels)  # 将每个通道堆叠在一起
        filtered_feat_tensor = torch.tensor(filtered_feat_np, device=feat.device, dtype=feat.dtype)  # 转换回 tensor
        filtered_feats.append(filtered_feat_tensor)

    return tuple(filtered_feats)  # 返回过滤后的特征图


#done cv2版本
def apply_medianBlur_filter_to_image_cv2(features, kernel_size=3):
    filtered_feats = []

    for feat in features:
        # 将 PyTorch tensor 转换为 NumPy 数组，使用 detach() 以避免梯度计算
        feat_np = feat.detach().cpu().numpy()  # 这里修改为使用 detach()

        # 遍历每个通道进行高斯模糊
        filtered_channels = []
        for c in range(feat_np.shape[0]):  # feat_np 有形状 (C, H, W)
            channel = feat_np[c]  # 提取单个通道
            # 使用 OpenCV 的高斯滤波器
            filtered_channel = cv2.medianBlur(channel, kernel_size)
            filtered_channels.append(filtered_channel)

        # 将过滤后的通道合并，并转换回 PyTorch tensor
        filtered_feat_np = np.stack(filtered_channels)  # 将每个通道堆叠在一起
        filtered_feat_tensor = torch.tensor(filtered_feat_np, device=feat.device, dtype=feat.dtype)  # 转换回 tensor
        filtered_feats.append(filtered_feat_tensor)

    return tuple(filtered_feats)  # 返回过滤后的特征图


# done cv2版本 应用在原始图像而不是特征上，不需要for循环考虑多尺度特征的处理；
#  注意这里使用单通道解决方式和多通道同时解决的方式是等价的，注意多通道的形式使用前需要先将图像从chw转成hwc的形式，否则是错误的
def apply_gaussian_filter_to_image_cv2_orginal_image(features, kernel_size=3, sigma=1):
    filtered_feats = []

    for feat in features:
        # 将 PyTorch tensor 转换为 NumPy 数组，使用 detach() 以避免梯度计算
        feat_np = feat.detach().cpu().numpy()  # 这里修改为使用 detach()

        # 遍历每个通道进行高斯模糊
        filtered_channels = []
        for c in range(feat_np.shape[0]):  # feat_np 有形状 (C, H, W)
            channel = feat_np[c]  # 提取单个通道
            # 使用 OpenCV 的高斯滤波器
            filtered_channel = cv2.GaussianBlur(channel, (kernel_size, kernel_size), sigma)
            filtered_channels.append(filtered_channel)

        # 将过滤后的通道合并，并转换回 PyTorch tensor
        filtered_feat_np = np.stack(filtered_channels)  # 将每个通道堆叠在一起
        filtered_feat_tensor = torch.tensor(filtered_feat_np, device=feat.device, dtype=feat.dtype)  # 转换回 tensor
        filtered_feats.append(filtered_feat_tensor)

    return torch.stack(filtered_feats)  # 返回过滤后的特征图



# 定义添加高斯噪声的函数
def add_gaussian_noise(images, mean=0, std=0.1):
    noise = torch.randn_like(images) * std + mean
    return images + noise


# 封装下采样和扩展为一个函数
def downsample_and_expand(images, scale_factor=0.5):
    # 使用F.interpolate进行下采样
    downsampled_images = F.interpolate(images, scale_factor=scale_factor, mode='bilinear', align_corners=False)

    # 扩展回原始尺寸
    expanded_images = F.interpolate(downsampled_images, size=images.shape[2:], mode='bilinear', align_corners=False)

    return expanded_images