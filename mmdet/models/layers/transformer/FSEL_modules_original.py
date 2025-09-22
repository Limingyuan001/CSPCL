import torch
import torch.nn as nn
import torch.nn.functional as F
import fvcore.nn.weight_init as weight_init
from einops import rearrange
import numbers


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

    def initialize(self):
        weight_init(self)


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

    def initialize(self):
        weight_init(self)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.weight1 = nn.Sequential(
            nn.Conv2d(dim*2, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim*2, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):

        x_f = torch.abs(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float()))
        x_f_gelu = F.gelu(x_f) * x_f

        x_s   = self.dwconv1(x)
        x_s_gelu = F.gelu(x_s) * x_s

        x_f = torch.fft.fft2(torch.cat((x_f_gelu,x_s_gelu),1))
        x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f.real) * x_f))

        x_s = self.dwconv2(torch.cat((x_f_gelu,x_s_gelu),1))
        out = self.project_out(torch.cat((x_f,x_s),1))

        return out

    def initialize(self):
        weight_init(self)

# todo 尝试对EFFN进行化简
class FeedForwardv2(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv2, self).__init__()

        self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.weight1 = nn.Sequential(
            nn.Conv2d(dim*2, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim*2, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):

        x_f = torch.abs(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float()))
        x_f_gelu = F.gelu(x_f) * x_f

        x_s   = self.dwconv1(x)
        x_s_gelu = F.gelu(x_s) * x_s

        x_f = torch.fft.fft2(torch.cat((x_f_gelu,x_s_gelu),1))
        x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f.real) * x_f))

        # done 2024/12/28 感觉这行没必要存在了，因为没必要对空间特征在融合一次频域特征，这个工作x_f已经做了
        # x_s = self.dwconv2(torch.cat((x_f_gelu,x_s_gelu),1))
        out = self.project_out(torch.cat((x_f,x_s_gelu),1))

        return out

    def initialize(self):
        weight_init(self)


# todo 尝试对EFFN进行化简
class FeedForwardv3(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv3, self).__init__()

        self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.weight1 = nn.Sequential(
            nn.Conv2d(dim*2, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim*2, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):

        x_f = torch.abs(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float()))
        x_f_gelu = F.gelu(x_f) * x_f

        x_s   = self.dwconv1(x)
        x_s_gelu = F.gelu(x_s) * x_s

        # x_f = torch.fft.fft2(torch.cat((x_f_gelu,x_s_gelu),1))
        # x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f.real) * x_f))
        # todo 这个地方没必要再用一次fft,也没必要再乘一次 * x_f
        x_f = torch.cat((x_f_gelu,x_s_gelu),1)
        x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f)))

        # done 2024/12/28 感觉这行没必要存在了，因为没必要对空间特征在融合一次频域特征，这个工作x_f已经做了
        # x_s = self.dwconv2(torch.cat((x_f_gelu,x_s_gelu),1))
        # out = self.project_out4dim(torch.cat((x_f,x_s),1))

        out = self.project_out(torch.cat((x_f,x_s_gelu),1))

        return out

    def initialize(self):
        weight_init(self)
# todo 尝试对EFFN进行化简
class FeedForwardv4(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv4, self).__init__()

        self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        # self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.weight1 = nn.Sequential(
            nn.Conv2d(dim*2, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim*2, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):

        x_f = torch.abs(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float()))
        x_f_gelu = F.gelu(x_f) * x_f

        x_s   = self.dwconv1(x)
        x_s_gelu = F.gelu(x_s) * x_s

        # x_f = torch.fft.fft2(torch.cat((x_f_gelu,x_s_gelu),1))
        # x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f.real) * x_f))
        # todo 这个地方没必要再用一次fft,也没必要再乘一次 * x_f
        x_f = torch.cat((x_f_gelu,x_s_gelu),1)
        x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f)))

        # done 2024/12/28 感觉这行没必要存在了，因为没必要对空间特征在融合一次频域特征，这个工作x_f已经做了
        x_s = self.dwconv2(torch.cat((x_f_gelu,x_s_gelu),1))
        out = self.project_out4dim(torch.cat((x_f,x_s),1))

        # out = self.project_out(torch.cat((x_f,x_s_gelu),1))

        return out

    def initialize(self):
        weight_init(self)

# todo 尝试对EFFN进行化简到类似FFN的情况
class FeedForwardv5(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv5, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        # # self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        # self.weight = nn.Sequential(
        #     nn.Conv2d(dim, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim, 1, bias=True),
        #     nn.Sigmoid())
        # self.weight1 = nn.Sequential(
        #     nn.Conv2d(dim*2, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim*2, 1, bias=True),
        #     nn.Sigmoid())

        self.bottleneck = nn.Sequential(
            nn.Conv2d(dim, int(dim / 4), kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
        )


    def forward(self, x):

        out = self.bottleneck(x)
        return out

    def initialize(self):
        weight_init(self)
# todo 尝试对EFFN进行化简到类似FFN的情况
class FeedForwardv6(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv6, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        # # self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        # self.weight = nn.Sequential(
        #     nn.Conv2d(dim, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim, 1, bias=True),
        #     nn.Sigmoid())
        # self.weight1 = nn.Sequential(
        #     nn.Conv2d(dim*2, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim*2, 1, bias=True),
        #     nn.Sigmoid())

        self.bottleneck = nn.Sequential(

            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),  # inplace=True表示进行原地操作，一般默认为False，表示新建一个变量存储操作
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dim)
        )


    def forward(self, x):

        out = self.bottleneck(x)
        return out

    def initialize(self):
        weight_init(self)

# todo 尝试对EFFN进行化简到类似FFN的情况
class FeedForwardv7(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv7, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        # # self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        # self.weight = nn.Sequential(
        #     nn.Conv2d(dim, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim, 1, bias=True),
        #     nn.Sigmoid())
        # self.weight1 = nn.Sequential(
        #     nn.Conv2d(dim*2, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim*2, 1, bias=True),
        #     nn.Sigmoid())

        self.bottleneck = nn.Sequential(
            nn.Conv2d(dim, int(dim / 4), kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
        )


    def forward(self, x):

        out = self.bottleneck(x)
        out = self.bottleneck(out)

        return out

    def initialize(self):
        weight_init(self)
# todo 尝试对EFFN进行化简到类似FFN的情况
class FeedForwardv8(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv8, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        # # self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        # self.weight = nn.Sequential(
        #     nn.Conv2d(dim, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim, 1, bias=True),
        #     nn.Sigmoid())
        # self.weight1 = nn.Sequential(
        #     nn.Conv2d(dim*2, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim*2, 1, bias=True),
        #     nn.Sigmoid())

        self.bottleneck = nn.Sequential(
            nn.Conv2d(dim, int(dim / 4), kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
        )


    def forward(self, x):

        out = self.bottleneck(x)
        return out

    def initialize(self):
        weight_init(self)
# todo 尝试对EFFN进行化简到类似FFN的情况
class FeedForwardv9(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv9, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        # self.project_out4dim = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        # # self.project_out = nn.Conv2d(dim*3, dim, kernel_size=1, bias=bias)
        # self.weight = nn.Sequential(
        #     nn.Conv2d(dim, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim, 1, bias=True),
        #     nn.Sigmoid())
        # self.weight1 = nn.Sequential(
        #     nn.Conv2d(dim*2, dim // 16, 1, bias=True),
        #     nn.BatchNorm2d(dim // 16),
        #     nn.ReLU(True),
        #     nn.Conv2d(dim // 16, dim*2, 1, bias=True),
        #     nn.Sigmoid())

        self.bottleneck = nn.Sequential(
            nn.Conv2d(dim, int(dim / 4), kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            # nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=1, bias=False),
            # nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=2, dilation=2, groups=dim // 8, bias=False),  #226
            nn.Conv2d(int(dim / 4), int(dim / 4), kernel_size=3, stride=1, padding=2, dilation=2, bias=False),  #227

            nn.BatchNorm2d(int(dim / 4)),
            nn.ReLU(inplace=True),
            nn.Conv2d(int(dim / 4), dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
        )


    def forward(self, x):

        out = self.bottleneck(x)
        return out

    def initialize(self):
        weight_init(self)

class FeedForwardv10(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv10, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim, bias=bias)
        self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.weight1 = nn.Sequential(
            nn.Conv2d(dim*2, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim*2, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):

        x_f = torch.abs(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float()))
        x_f_gelu = F.gelu(x_f) * x_f

        x_s   = self.dwconv1(x)
        x_s_gelu = F.gelu(x_s) * x_s

        x_f = torch.fft.fft2(torch.cat((x_f_gelu,x_s_gelu),1))
        x_f = torch.abs(torch.fft.ifft2(self.weight1(x_f.real) * x_f))

        x_s = self.dwconv2(torch.cat((x_f_gelu,x_s_gelu),1))
        out = self.project_out(torch.cat((x_f,x_s),1))

        return out

    def initialize(self):
        weight_init(self)

#todo 把v10改成正常的残差门控形式，并且第一阶段需要加上ifft，确保每个阶段的两个路径出来的都是实数形式。2025/3/6
class FeedForwardv11(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForwardv11, self).__init__()

        # self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1,groups=dim, bias=bias)
        # self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)
        self.dwconv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim, bias=bias)
        self.dwconv2 = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim, bias=bias)
        self.project_out = nn.Conv2d(dim*4, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.weight1 = nn.Sequential(
            nn.Conv2d(dim*2, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim*2, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):

        # todo 第一阶段的频域特征结果
        x_f=torch.abs(torch.fft.ifft2(F.gelu(self.weight(torch.fft.fft2(x.float()).real))))
        P_cf = x * x_f

        # todo 第一阶段的空间特征结果
        x_s   = self.dwconv1(x)
        P_cs = x * x_s

        P_hcc=torch.cat((P_cf,P_cs),1)

        # todo 第二阶段的频域
        P_hcf = torch.abs(torch.fft.ifft2(self.weight1(torch.fft.fft2(P_hcc.float()).real)))

        # todo 第二阶段的空间域
        P_hcs = self.dwconv2(P_hcc)

        out = self.project_out(torch.cat((P_hcf,P_hcs),1))

        return out

    def initialize(self):
        weight_init(self)
def custom_complex_normalization(input_tensor, dim=-1):
    real_part = input_tensor.real
    imag_part = input_tensor.imag
    norm_real = F.softmax(real_part, dim=dim)
    norm_imag = F.softmax(imag_part, dim=dim)

    normalized_tensor = torch.complex(norm_real, norm_imag)

    return normalized_tensor

class Attention_F(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_F, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())

        q_f = rearrange(q_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        attn_f = custom_complex_normalization(attn_f, dim=-1)
        out_f = torch.abs(torch.fft.ifft2(attn_f @ v_f))
        out_f = rearrange(out_f, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f,out_f_l),1))
        return out
# 整体上看原版的是没问题的，先利用fft2得到频域复数，然后用注意力机制后，使用ifft2的到空间域复数，再abs/.real转成实数(由于结果是复数，并且虚部为零，所以取abs或者.real都行)，来表示学习到的空间特征
class Attention_Fv3(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Fv3, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        attn_f = custom_complex_normalization(attn_f, dim=-1)
        out_f = torch.abs(torch.fft.ifft2(attn_f @ v_f))  # 注意反变换之后结果还是复数，整个self attn都是在频域复数空间操作的，经过ifft变换得到空间域的复数结果，再计算模长得到空间域的实数结果
        out_f = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f,out_f_l),1))
        return out

# todo 试图将x进行fft中的幅值进行self-attn 最好按照CC来，在和保留的phase得到freq的复数结果，再ifft得到空间域复数结果，在abs取模得到实数结果
class Attention_Fv6CC(nn.Module):
    # done Fv6CC是 CC注意力图的版本
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Fv6CC, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())

        # todo 先不使用位移频谱进行中心化。到时候再试试转移的
        # # 3. 移位频谱
        # q_f = torch.fft.fftshift(q_f)
        # k_f = torch.fft.fftshift(k_f)
        # v_f = torch.fft.fftshift(v_f)

        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)  # todo 这个地方得改成实数归一化。。。
        attn_f = attn_f.softmax(dim=-1)
        out_f = torch.abs(torch.fft.ifft2(attn_f @ v_f))  # 得到了学习后的幅值
        out_f_m = rearrange(out_f, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        # 结合out_f_m与x_f_phase_spectrum得到复数结果

        # 5. 反变换：将幅值和相位组合成复数频域表示
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)
        # 6 将空间域的复数特征转成实数
        out_f = torch.abs(out_f)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f,out_f_l),1))
        return out

class Attention_Fv6NN(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Fv6NN, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())

        # todo 先不使用位移频谱进行中心化。到时候再试试转移的
        # # 3. 移位频谱
        # q_f = torch.fft.fftshift(q_f)
        # k_f = torch.fft.fftshift(k_f)
        # v_f = torch.fft.fftshift(v_f)

        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = torch.abs(torch.fft.ifft2(attn_f @ v_f))  # 注意反变换之后结果还是复数，整个self attn都是在频域复数空间操作的，经过ifft变换得到空间域的复数结果，再计算模长得到空间域的实数结果
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        # 5. 反变换：将幅值和相位组合成复数频域表示
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)
        # 6 将空间域的复数特征转成实数
        out_f = torch.abs(out_f)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f,out_f_l),1))
        return out


class Attention_Fv6NNv2(nn.Module):
    def __init__(self, dim, num_heads, bias, ):
        super(Attention_Fv6NNv2, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())

        # todo 先不使用位移频谱进行中心化。到时候再试试转移的
        # # 3. 移位频谱
        # q_f = torch.fft.fftshift(q_f)
        # k_f = torch.fft.fftshift(k_f)
        # v_f = torch.fft.fftshift(v_f)

        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = attn_f @ v_f  # 2024/12/17之前的版本在这里傅里叶反变换加abs得到空间域信息，感觉没必要，这里本来就是幅值信息才对，因为后面还要用来进行幅频组合呢
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        # 5. 反变换：将幅值和相位组合成复数频域表示
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)
        # 6 将空间域的复数特征转成实数
        out_f = torch.abs(out_f)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f, out_f_l), 1))
        return out


#  done v2忘记将频域信息转成空间域信息了。。
class Attention_Fv6NNv3(nn.Module):
    def __init__(self, dim, num_heads, bias, ):
        super(Attention_Fv6NNv3, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())


        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = attn_f @ v_f  # 2024/12/17之前的版本在这里傅里叶反变换加abs得到空间域信息，感觉没必要，这里本来就是幅值信息才对，因为后面还要用来进行幅频组合呢
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        # # 创建复数频域信号
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)

        # 6 将空间域的复数特征转成实数，第一步需要快速傅里叶反变换，得到空间域的复数表征，第二部得到实数部分/幅值 (因为虚部是0)
        out_f = torch.fft.ifft2(out_f)  # todo 检查一下这里是不是虚部是0， 答基本上e-7j，应该是计算的是误差，和零没啥区别了
        out_f = torch.abs(out_f)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f, out_f_l), 1))
        return out

#  done v2忘记将频域信息转成空间域信息了。。
#  todo v3和以前的版本都是使用abs来从ifft得到的空间域复数特征获取获取空间域实数特征的，这里有问题，因为实部可能是负值！
class Attention_Fv6NNv4(nn.Module):
    def __init__(self, dim, num_heads, bias, ):
        super(Attention_Fv6NNv4, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())


        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = attn_f @ v_f  # 2024/12/17之前的版本在这里傅里叶反变换加abs得到空间域信息，感觉没必要，这里本来就是幅值信息才对，因为后面还要用来进行幅频组合呢
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        # # 创建复数频域信号
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)

        # 6 将空间域的复数特征转成实数，第一步需要快速傅里叶反变换，得到空间域的复数表征，第二部得到实数部分/幅值 (因为虚部是0)
        out_f = torch.fft.ifft2(out_f)  # todo 检查一下这里是不是虚部是0， 答基本上e-7j，应该是计算的是误差，和零没啥区别了
        out_f = out_f.real

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f, out_f_l), 1))
        return out

#  todo v3和以前的版本都是使用abs来从ifft得到的空间域复数特征获取获取空间域实数特征的，这里有问题，因为实部可能是负值！
#   将原本的abs也改成.real形式
class Attention_Fv6NNv5(nn.Module):
    def __init__(self, dim, num_heads, bias, ):
        super(Attention_Fv6NNv5, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())

    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())


        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = attn_f @ v_f  # 2024/12/17之前的版本在这里傅里叶反变换加abs得到空间域信息，感觉没必要，这里本来就是幅值信息才对，因为后面还要用来进行幅频组合呢
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        # # 创建复数频域信号
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)

        # 6 将空间域的复数特征转成实数，第一步需要快速傅里叶反变换，得到空间域的复数表征，第二部得到实数部分/幅值 (因为虚部是0)
        out_f = torch.fft.ifft2(out_f)  # todo 检查一下这里是不是虚部是0， 答基本上e-7j，应该是计算的是误差，和零没啥区别了
        out_f = out_f.real

        # out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        out_f_l = torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float()))
        out_f_l = out_f_l.real
        out = self.project_out(torch.cat((out_f, out_f_l), 1))
        return out

#  todo v3和以前的版本都是使用abs来从ifft得到的空间域复数特征获取获取空间域实数特征的，这里有问题，因为实部可能是负值！
#   将原本的abs也改成.real形式,在v5的基础上再加一个LN
class Attention_Fv6NNv6(nn.Module):
    def __init__(self, dim, num_heads, bias, ):
        super(Attention_Fv6NNv6, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.norm1 = LayerNorm(dim, 'WithBias')
        self.norm2 = LayerNorm(dim, 'WithBias')

    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())


        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱 -pai~pai

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = attn_f @ v_f  # 2024/12/17之前的版本在这里傅里叶反变换加abs得到空间域信息，感觉没必要，这里本来就是幅值信息才对，因为后面还要用来进行幅频组合呢
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        # # 创建复数频域信号
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)

        # 6 将空间域的复数特征转成实数，第一步需要快速傅里叶反变换，得到空间域的复数表征，第二部得到实数部分/幅值 (因为虚部是0)
        out_f = torch.fft.ifft2(out_f)  # todo 检查一下这里是不是虚部是0， 答基本上e-7j，应该是计算的是误差，和零没啥区别了
        out_f = out_f.real
        out_f = self.norm1(out_f)

        # out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        out_f_l = torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float()))
        out_f_l = out_f_l.real
        out_f_l = self.norm2(out_f_l)
        out = self.project_out(torch.cat((out_f, out_f_l), 1))
        return out

#  todo Attention_Fv6NNv6_p 2025/2/25 Attention_Fv6NNv6基础上改成修正phase而不修正magnitude
class Attention_Fv6NNv6_p(nn.Module):
    def __init__(self, dim, num_heads, bias, ):
        super(Attention_Fv6NNv6_p, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
        self.norm1 = LayerNorm(dim, 'WithBias')
        self.norm2 = LayerNorm(dim, 'WithBias')

    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())


        # 4. 计算幅值谱和相位谱
        # q_f = torch.abs(q_f)  # 幅值谱
        # k_f = torch.abs(k_f)  # 幅值谱
        # v_f = torch.abs(v_f)  # 幅值谱
        q_f = torch.angle(q_f)  # 相位谱 -pai~pai
        k_f = torch.angle(k_f)  # 相位谱 -pai~pai
        v_f = torch.angle(v_f)  # 相位谱 -pai~pai

        # x_f_phase_spectrum = torch.angle(x_f)  # 相位谱
        out_f_m = torch.abs(x_f)  # 幅值谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)

        out_f = attn_f @ v_f  # 2024/12/17之前的版本在这里傅里叶反变换加abs得到空间域信息，感觉没必要，这里本来就是幅值信息才对，因为后面还要用来进行幅频组合呢
        # out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)
        # 改成相位
        x_f_phase_spectrum = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)
        # todo 修正x_f_phase_spectrum取值范围为-pai 到 pai
        x_f_phase_spectrum = torch.clamp(x_f_phase_spectrum, min=-3.1415, max=3.1415)
        # # 创建复数频域信号
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)

        #########

        # 6 将空间域的复数特征转成实数，第一步需要快速傅里叶反变换，得到空间域的复数表征，第二部得到实数部分/幅值 (因为虚部是0)
        out_f = torch.fft.ifft2(out_f)  # todo 检查一下这里是不是虚部是0， 答基本上e-7j，应该是计算的是误差，和零没啥区别了
        out_f = out_f.real
        out_f = self.norm1(out_f)

        # out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float())))
        out_f_l = torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real) * torch.fft.fft2(x.float()))
        out_f_l = out_f_l.real
        out_f_l = self.norm2(out_f_l)
        out = self.project_out(torch.cat((out_f, out_f_l), 1))
        return out

# todo 试图将x进行fft中的幅值进行self-attn 最好按照CC来，在和保留的phase得到freq的复数结果，再ifft得到空间域复数结果，在abs取模得到实数结果
class Attention_Fv6CCshift(nn.Module):
    # done Fv6CCshift是 CC注意力图的版本, 并且幅值再学习前经过改成了中心形式，并且没有
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Fv6CCshift, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())

        # todo 先不使用位移频谱进行中心化。到时候再试试转移的
        # # 3. 移位频谱
        q_f = torch.fft.fftshift(q_f)
        k_f = torch.fft.fftshift(k_f)
        v_f = torch.fft.fftshift(v_f)

        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)  # todo 这个地方得改成实数归一化。。。
        attn_f = attn_f.softmax(dim=-1)
        out_f = torch.abs(torch.fft.ifft2(attn_f @ v_f))  # 得到了学习后的幅值
        out_f_m = rearrange(out_f, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out_f_m = torch.fft.fftshift(out_f_m)

        # 结合out_f_m与x_f_phase_spectrum得到复数结果

        # 5. 反变换：将幅值和相位组合成复数频域表示
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)
        # 6 将空间域的复数特征转成实数
        out_f = torch.abs(out_f)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f,out_f_l),1))
        return out
class Attention_Fv6NNshift(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Fv6NNshift, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)
        self.weight = nn.Sequential(
            nn.Conv2d(dim, dim // 16, 1, bias=True),
            nn.BatchNorm2d(dim // 16),
            nn.ReLU(True),
            nn.Conv2d(dim // 16, dim, 1, bias=True),
            nn.Sigmoid())
    def forward(self, x):
        b, c, h, w = x.shape

        q_f = torch.fft.fft2(x.float())
        k_f = torch.fft.fft2(x.float())
        v_f = torch.fft.fft2(x.float())
        x_f = torch.fft.fft2(x.float())

        # todo 先不使用位移频谱进行中心化。到时候再试试转移的
        # 3. 移位频谱
        q_f = torch.fft.fftshift(q_f)
        k_f = torch.fft.fftshift(k_f)
        v_f = torch.fft.fftshift(v_f)

        # 4. 计算幅值谱和相位谱
        q_f = torch.abs(q_f)  # 幅值谱
        k_f = torch.abs(k_f)  # 幅值谱
        v_f = torch.abs(v_f)  # 幅值谱

        x_f_phase_spectrum = torch.angle(x_f)  # 相位谱

        q_f = rearrange(q_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_f = rearrange(k_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_f = rearrange(v_f, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        q_f = torch.nn.functional.normalize(q_f, dim=-1)
        k_f = torch.nn.functional.normalize(k_f, dim=-1)
        attn_f = (q_f @ k_f.transpose(-2, -1)) * self.temperature
        # attn_f = custom_complex_normalization(attn_f, dim=-1)
        attn_f = attn_f.softmax(dim=-1)
        out_f = torch.abs(torch.fft.ifft2(attn_f @ v_f))  # 注意反变换之后结果还是复数，整个self attn都是在频域复数空间操作的，经过ifft变换得到空间域的复数结果，再计算模长得到空间域的实数结果
        out_f_m = out_f.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        out_f_m = torch.fft.fftshift(out_f_m)

        # 5. 反变换：将幅值和相位组合成复数频域表示
        out_f = out_f_m * torch.exp(1j * x_f_phase_spectrum)
        # 6 将空间域的复数特征转成实数
        out_f = torch.abs(out_f)

        out_f_l = torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(x.float()).real)*torch.fft.fft2(x.float())))
        out = self.project_out(torch.cat((out_f,out_f_l),1))
        return out

class Attention_S(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_S, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv1conv_1 = nn.Conv2d(dim,dim,kernel_size=1)
        self.qkv2conv_1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.qkv3conv_1 = nn.Conv2d(dim, dim, kernel_size=1)


        self.qkv1conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.qkv2conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.qkv3conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)

        self.qkv1conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.qkv2conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.qkv3conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)


        self.conv_3      = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.conv_5      = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q_s = torch.cat((self.qkv1conv_3(self.qkv1conv_1(x)),self.qkv1conv_5(self.qkv1conv_1(x))),1)
        k_s = torch.cat((self.qkv2conv_3(self.qkv2conv_1(x)),self.qkv2conv_5(self.qkv2conv_1(x))),1)
        v_s = torch.cat((self.qkv3conv_3(self.qkv3conv_1(x)),self.qkv3conv_5(self.qkv3conv_1(x))),1)

        q_s = rearrange(q_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_s = rearrange(k_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_s = rearrange(v_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_s = torch.nn.functional.normalize(q_s, dim=-1)
        k_s = torch.nn.functional.normalize(k_s, dim=-1)
        attn_s = (q_s @ k_s.transpose(-2, -1)) * self.temperature
        attn_s = attn_s.softmax(dim=-1)
        out_s = (attn_s @ v_s)
        out_s = rearrange(out_s, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out_s_l = torch.cat((self.conv_3(x),self.conv_5(x)),1)
        out = self.project_out(torch.cat((out_s,out_s_l),1))

        return out

    def initialize(self):
        weight_init(self)

class Attention_Sv3(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Sv3, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv1conv_1 = nn.Conv2d(dim,dim,kernel_size=1)
        self.qkv2conv_1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.qkv3conv_1 = nn.Conv2d(dim, dim, kernel_size=1)


        self.qkv1conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.qkv2conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.qkv3conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)

        self.qkv1conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.qkv2conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.qkv3conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)


        self.conv_3      = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.conv_5      = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q_s = torch.cat((self.qkv1conv_3(self.qkv1conv_1(x)),self.qkv1conv_5(self.qkv1conv_1(x))),1)
        k_s = torch.cat((self.qkv2conv_3(self.qkv2conv_1(x)),self.qkv2conv_5(self.qkv2conv_1(x))),1)
        v_s = torch.cat((self.qkv3conv_3(self.qkv3conv_1(x)),self.qkv3conv_5(self.qkv3conv_1(x))),1)

        q_s = rearrange(q_s, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k_s = rearrange(k_s, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        v_s = rearrange(v_s, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        q_s = torch.nn.functional.normalize(q_s, dim=-1)
        k_s = torch.nn.functional.normalize(k_s, dim=-1)
        attn_s = (q_s @ k_s.transpose(-2, -1)) * self.temperature
        attn_s = attn_s.softmax(dim=-1)
        out_s = (attn_s @ v_s)

        out_s = out_s.transpose(1, 2).reshape(b, h, w, c).permute(0, 3, 1, 2)

        out_s_l = torch.cat((self.conv_3(x),self.conv_5(x)),1)
        out = self.project_out(torch.cat((out_s,out_s_l),1))

        return out

    def initialize(self):
        weight_init(self)
# todo 空洞卷积版本
class Attention_Sv4(nn.Module):
    def __init__(self, dim, num_heads, bias,):
        super(Attention_Sv4, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv1conv_1 = nn.Conv2d(dim,dim,kernel_size=1)
        self.qkv2conv_1 = nn.Conv2d(dim, dim, kernel_size=1)
        self.qkv3conv_1 = nn.Conv2d(dim, dim, kernel_size=1)


        self.qkv1conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim//2, bias=bias)
        self.qkv2conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim//2, bias=bias)
        self.qkv3conv_3 = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=2, dilation=2, groups=dim//2, bias=bias)

        self.qkv1conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=4, dilation=2, groups=dim//2, bias=bias)
        self.qkv2conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=4, dilation=2, groups=dim//2, bias=bias)
        self.qkv3conv_5 = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=4, dilation=2, groups=dim//2, bias=bias)


        self.conv_3      = nn.Conv2d(dim, dim//2, kernel_size=3, stride=1, padding=1, groups=dim//2, bias=bias)
        self.conv_5      = nn.Conv2d(dim, dim // 2, kernel_size=5, stride=1, padding=2, groups=dim//2, bias=bias)
        self.project_out = nn.Conv2d(dim*2, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q_s = torch.cat((self.qkv1conv_3(self.qkv1conv_1(x)),self.qkv1conv_5(self.qkv1conv_1(x))),1)
        k_s = torch.cat((self.qkv2conv_3(self.qkv2conv_1(x)),self.qkv2conv_5(self.qkv2conv_1(x))),1)
        v_s = torch.cat((self.qkv3conv_3(self.qkv3conv_1(x)),self.qkv3conv_5(self.qkv3conv_1(x))),1)

        q_s = rearrange(q_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k_s = rearrange(k_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v_s = rearrange(v_s, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q_s = torch.nn.functional.normalize(q_s, dim=-1)
        k_s = torch.nn.functional.normalize(k_s, dim=-1)
        attn_s = (q_s @ k_s.transpose(-2, -1)) * self.temperature
        attn_s = attn_s.softmax(dim=-1)
        out_s = (attn_s @ v_s)
        out_s = rearrange(out_s, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out_s_l = torch.cat((self.conv_3(x),self.conv_5(x)),1)
        out = self.project_out(torch.cat((out_s,out_s_l),1))

        return out

    def initialize(self):
        weight_init(self)
class Module1(nn.Module):
    def __init__(self, mode='dilation', dim=128, num_heads=8, ffn_expansion_factor=4, bias=False,
                 LayerNorm_type='WithBias'):
        super(Module1, self).__init__()
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn_S = Attention_S(dim, num_heads, bias)
        self.attn_F = Attention_F(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + torch.add(self.attn_F(self.norm1(x)),self.attn_S(self.norm1(x)))
        x = x + self.ffn(self.norm2(x))
        return x

class Modulev3(nn.Module):
    def __init__(self, mode='dilation', dim=128, num_heads=8, ffn_expansion_factor=4, bias=False,
                 LayerNorm_type='WithBias'):
        super(Modulev3, self).__init__()
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn_Sv3 = Attention_Sv3(dim, num_heads, bias)
        self.attn_Fv3 = Attention_Fv3(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + torch.add(self.attn_Fv3(self.norm1(x)),self.attn_Sv3(self.norm1(x)))  # 12
        x = x + self.ffn(self.norm2(x))
        return x

class ETB(nn.Module): # ETB (Entanglement Transformer Block)
    def __init__(self, in_channel, out_channel):
        super(ETB, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Module1 = Module1(dim=out_channel)

    def forward(self, x):
        x0 = self.conv1(x)
        x_FT = self.Module1(x0)
        x    = self.reduce(torch.cat((x0,x_FT),1))+x
        return x

class ETBv1(nn.Module): # ETB (Entanglement Transformer Block)
    def __init__(self, in_channel, out_channel):
        super(ETBv1, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Module1 = Module1(dim=out_channel)

    def forward(self, x):
        x0 = self.conv1(x)
        x_FT = self.Module1(x0)
        # x    = self.reduce(torch.cat((x0,x_FT),1))+x0
        x    = self.reduce(torch.cat((x0,x_FT),1))+x
        return x
class ETBv2(nn.Module): # ETB (Entanglement Transformer Block)
    def __init__(self, in_channel, out_channel):
        super(ETBv2, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Module1 = Module1(dim=out_channel)

    def forward(self, x):
        # x0 = self.conv1(x)
        x_FT = self.Module1(x)
        # x    = self.reduce(torch.cat((x0,x_FT),1))+x0
        x    = self.reduce(torch.cat((x,x_FT),1))+x
        return x
class ETBv3(nn.Module): #  N*N形式的ETBv2，需要使用Modulev3，配合Attention_Sv3 Attention_Fv3
    def __init__(self, in_channel, out_channel):
        super(ETBv3, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Modulev3 = Modulev3(dim=out_channel)

    def forward(self, x):
        # x0 = self.conv1(x)
        x_FT = self.Modulev3(x)
        # x    = self.reduce(torch.cat((x0,x_FT),1))+x0
        x    = self.reduce(torch.cat((x,x_FT),1))+x
        return x

class ETBv4(nn.Module): #  N*N形式的ETBv2，需要使用Modulev3，配合Attention_Sv3 Attention_Fv3
    def __init__(self, in_channel, out_channel):
        super(ETBv4, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Modulev4 = Modulev4(dim=out_channel)

    def forward(self, x):
        x0 = self.conv1(x)
        x_FT = self.Modulev4(x0)
        # x    = self.reduce(torch.cat((x0,x_FT),1))+x0
        x    = self.reduce(torch.cat((x,x_FT),1))+x
        return x

class Modulev4(nn.Module):
    def __init__(self, mode='dilation', dim=128, num_heads=8, ffn_expansion_factor=4, bias=False,
                 LayerNorm_type='WithBias'):
        super(Modulev4, self).__init__()
        self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn_Sv3 = Attention_Sv3(dim, num_heads, bias)
        self.attn_Fv3 = Attention_Fv3(dim, num_heads, bias)
        self.attn_S = Attention_S(dim, num_heads, bias)
        self.attn_F = Attention_F(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        # x = x + torch.add(self.attn_Fv3(self.norm1(x)),self.attn_Sv3(self.norm1(x)))

        # x = x + self.attn_Fv3(self.norm1(x)) + self.attn_Sv3(self.norm1(x))  # 13 并不等价于modulev3，因为ETBv4使用了conv1 模仿ETBv1的形式
        # x = x + self.attn_F(self.norm1(x)) + self.attn_Sv3(self.norm1(x))  # 14
        # x = x + self.attn_Fv3(self.norm1(x)) + self.attn_S(self.norm1(x))  # 15 最佳单层66.4
        # x = x + self.attn_F(self.norm1(x)) + self.attn_S(self.norm1(x))  # 等价于 7
        # x = x + self.attn_F(self.norm1(x)) + self.attn_S(self.norm1(x)) + self.attn_Sv3(self.norm1(x))  # 16
        # x = x + self.attn_F(self.norm1(x)) + self.attn_S(self.norm1(x)) + self.attn_Fv3(self.norm1(x))  # 17
        # x = x + self.attn_F(self.norm1(x)) + self.attn_S(self.norm1(x)) + self.attn_Fv3(self.norm1(x)) + self.attn_Sv3(self.norm1(x))  # 18
        # x = x + self.attn_S(self.norm1(x)) + self.attn_Sv3(self.norm1(x))  # 19
        # x = x + self.attn_F(self.norm1(x)) + self.attn_Fv3(self.norm1(x))  # 20
        # x = x + self.attn_F(self.norm1(x))  # 21
        # x = x + self.attn_Fv3(self.norm1(x))  # 22
        # x = x + self.attn_S(self.norm1(x))  # 23
        x = x + self.attn_Sv3(self.norm1(x))  # 24

        x = x + self.ffn(self.norm2(x))
        return x

# todo 搞一个6层的ETB
class Modulev5layer(nn.Module):
    def __init__(self, mode='dilation', dim=128, num_heads=8, ffn_expansion_factor=4, bias=False,
                 LayerNorm_type='WithBias'):
        super(Modulev5layer, self).__init__()
        # self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        # self.attn_Sv3 = Attention_Sv3(dim, num_heads, bias)
        self.attn_Fv3 = Attention_Fv3(dim, num_heads, bias)
        self.attn_S = Attention_S(dim, num_heads, bias)
        # self.attn_F = Attention_F(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn_Fv3(self.norm1(x)) + self.attn_S(self.norm1(x))  # 15 最佳单层66.4
        x = x + self.ffn(self.norm2(x))
        return x

class Modulev5(nn.Module):
    def __init__(self, num_layers=1, **kwargs):
        super(Modulev5, self).__init__()
        # 通过ModuleList管理多个layer，每个Modulev5layer独立初始化
        self.layers = nn.ModuleList([Modulev5layer(**kwargs) for _ in range(num_layers)])

    def forward(self, x):
        # 输入x依次通过每个层
        for layer in self.layers:
            x = layer(x)
        return x

class ETBv5(nn.Module): #  N*N形式的ETBv2，需要使用Modulev3，配合Attention_Sv3 Attention_Fv3
    def __init__(self, in_channel, out_channel):
        super(ETBv5, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Modulev5 = Modulev5(dim=out_channel)

    def forward(self, x):
        x0 = self.conv1(x)
        x_FT = self.Modulev5(x0)  # done 在Module5模式下，通过了六次Module5layer
        x    = self.reduce(torch.cat((x,x_FT),1))+x
        return x

# todo 基于ETBv5的多层调用基础，更改Fv3注意力机制，改成对幅值单独处理，保留相位，再反变换的形式
class Modulev6layer(nn.Module):
    def __init__(self, mode='dilation', dim=128, num_heads=8, ffn_expansion_factor=4, bias=False,
                 LayerNorm_type='WithBias'):
        super(Modulev6layer, self).__init__()
        # self.project_out = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        # self.attn_Sv3 = Attention_Sv3(dim, num_heads, bias)
        # self.attn_Fv6CC = Attention_Fv6CC(dim, num_heads, bias)
        # self.attn_Fv6NN = Attention_Fv6NN(dim, num_heads, bias)  # 48-105
        # self.attn_Fv6NNv2 = Attention_Fv6NNv2(dim, num_heads, bias)  # done 2024/12/17
        # self.attn_Fv6NNv3 = Attention_Fv6NNv3(dim, num_heads, bias)  # done 2024/12/18 113
        # self.attn_Fv6NNv4 = Attention_Fv6NNv4(dim, num_heads, bias)  # done 2024/12/18 114
        # self.attn_Fv6NNv5 = Attention_Fv6NNv5(dim, num_heads, bias)  # done 2024/12/18 115
        self.attn_Fv6NNv6 = Attention_Fv6NNv6(dim, num_heads, bias)  # done 2024/12/18 115
        # self.attn_Fv6NNv6_p = Attention_Fv6NNv6_p(dim, num_heads, bias)  # done 2025/2/25

        # self.attn_Fv6CCshift = Attention_Fv6CCshift(dim, num_heads, bias)
        # self.attn_Fv6NNshift = Attention_Fv6NNshift(dim, num_heads, bias)

        self.attn_S = Attention_S(dim, num_heads, bias)
        self.attn_Sv4 = Attention_Sv4(dim, num_heads, bias)

        # self.attn_F = Attention_F(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        # self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        # self.ffnv2 = FeedForwardv2(dim, ffn_expansion_factor, bias)
        # self.ffnv3 = FeedForwardv3(dim, ffn_expansion_factor, bias)
        # self.ffnv4 = FeedForwardv4(dim, ffn_expansion_factor, bias)
        # self.ffnv5 = FeedForwardv5(dim, ffn_expansion_factor, bias)
        # self.ffnv6 = FeedForwardv6(dim, ffn_expansion_factor, bias)
        # self.ffnv7 = FeedForwardv7(dim, ffn_expansion_factor, bias)
        # self.ffnv8 = FeedForwardv8(dim, ffn_expansion_factor, bias)
        # self.ffnv9 = FeedForwardv9(dim, ffn_expansion_factor, bias)
        self.ffnv10 = FeedForwardv10(dim, ffn_expansion_factor, bias)
        # self.ffnv11 = FeedForwardv10(dim, ffn_expansion_factor, bias) # done 2025/3/6


    def forward(self, x):
        # x = x + self.attn_Fv6CC(self.norm1(x)) + self.attn_S(self.norm1(x))  # 33
        # x = x + self.attn_Fv6NN(self.norm1(x)) + self.attn_S(self.norm1(x))  # 34 39 41 42 44-105
        # x = x + self.attn_Fv6NNv2(self.norm1(x)) + self.attn_S(self.norm1(x))  # 106-112
        # x = x + self.attn_Fv6NNv3(self.norm1(x)) + self.attn_S(self.norm1(x))  # 113 116
        # x = x + self.attn_Fv6NNv4(self.norm1(x)) + self.attn_S(self.norm1(x))  # 114 117
        # x = x + self.attn_Fv6NNv5(self.norm1(x)) + self.attn_S(self.norm1(x))  # 115 118
        # x = x + self.attn_Fv6NNv6(self.norm1(x)) + self.attn_S(self.norm1(x))  # 218
        x = x + self.attn_Fv6NNv6(self.norm1(x)) + self.attn_Sv4(self.norm1(x))  # 218v2v3v4
        # x = x + self.attn_Fv6NNv6_p(self.norm1(x)) + self.attn_Sv4(self.norm1(x))  # 135 done 2025/2/25

        # x = x + self.attn_Fv6CCshift(self.norm1(x)) + self.attn_S(self.norm1(x))  # 35
        # x = x + self.attn_Fv6NNshift(self.norm1(x)) + self.attn_S(self.norm1(x))  # 36 40

        # x = x + self.attn_Fv6NN(self.norm1(x)) + self.attn_Sv3(self.norm1(x))  # 37-38

        # x = x + self.ffn(self.norm2(x)) # done 在 42开始尝试屏蔽掉EFFN部分，看看是不是没啥用
        # x = x + self.ffnv2(self.norm2(x))  # done 在 219开始尝试化简EFFN部分
        # x = x + self.ffnv3(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        # x = x + self.ffnv4(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        # x = x + self.ffnv5(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        # x = x + self.ffnv6(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        # x = x + self.ffnv8(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        # x = x + self.ffnv9(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        x = x + self.ffnv10(self.norm2(x))  # done 在 220开始尝试化简EFFN部分
        # x = x + self.ffnv11(self.norm2(x))  # 136 done 2025/3/6 按照原图进行设计

        return x



class Modulev6(nn.Module):
    def __init__(self, num_layers=1, **kwargs):
        super(Modulev6, self).__init__()
        # 通过ModuleList管理多个layer，每个Modulev6layer独立初始化
        self.layers = nn.ModuleList([Modulev6layer(**kwargs) for _ in range(num_layers)])

    def forward(self, x):
        # 输入x依次通过每个层
        for layer in self.layers:
            x = layer(x)
        return x

class ETBv6(nn.Module): #  N*N形式的ETBv2，需要使用Modulev3，配合Attention_Sv3 Attention_Fv3
    def __init__(self, in_channel, out_channel):
        super(ETBv6, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, 1), nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.reduce  = nn.Sequential(
            nn.Conv2d(out_channel*2, out_channel, 1),nn.BatchNorm2d(out_channel),nn.ReLU(True)
        )
        self.relu = nn.ReLU(True)
        self.Modulev6 = Modulev6(dim=out_channel)

    def forward(self, x):
        x0 = self.conv1(x)
        x_FT = self.Modulev6(x0)  # done 在Module5模式下，通过了六次Module5layer
        x    = self.reduce(torch.cat((x,x_FT),1))+x
        return x


class JDPM(nn.Module): # JDPM (Joint Domain Perception Module)
    def __init__(self, channels, in_channels):
        super(JDPM, self).__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, in_channels, 1), nn.BatchNorm2d(in_channels), nn.ReLU(True)
        )

        self.Dconv3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, 3, padding=3,dilation=3), nn.BatchNorm2d(in_channels), nn.ReLU(True)
        )

        self.Dconv5 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, 3, padding=5,dilation=5), nn.BatchNorm2d(in_channels), nn.ReLU(True)
        )
        self.Dconv7 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, 3, padding=7,dilation=7), nn.BatchNorm2d(in_channels), nn.ReLU(True)
        )
        self.Dconv9 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, 3, padding=9,dilation=9), nn.BatchNorm2d(in_channels),nn.ReLU(True)
        )

        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels * 5, in_channels, 1), nn.BatchNorm2d(in_channels),nn.ReLU(True)
        )

        self.out = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//2, kernel_size=3, padding=1), nn.BatchNorm2d(in_channels//2), nn.ReLU(True),
            nn.Conv2d(in_channels//2, 1, kernel_size=1)
        )

        self.weight = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 16, 1, bias=True),
            nn.BatchNorm2d(in_channels // 16),
            nn.ReLU(True),
            nn.Conv2d(in_channels // 16, in_channels, 1, bias=True),
            nn.Sigmoid())

        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(True)

    def forward(self, F1):

       F1_input  = self.conv1(F1)

       F1_3_s = self.Dconv3(F1_input)
       F1_3_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(F1_3_s.float()).real)*torch.fft.fft2(F1_3_s.float())))))
       F1_3 = torch.add(F1_3_s,F1_3_f)

       F1_5_s = self.Dconv5(F1_input + F1_3)
       F1_5_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(F1_5_s.float()).real)*torch.fft.fft2(F1_5_s.float())))))
       F1_5 = torch.add(F1_5_s, F1_5_f)

       F1_7_s = self.Dconv7(F1_input + F1_5)
       F1_7_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(F1_7_s.float()).real)*torch.fft.fft2(F1_7_s.float())))))
       F1_7 = torch.add(F1_7_s, F1_7_f)

       F1_9_s = self.Dconv9(F1_input + F1_7)
       F1_9_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(F1_9_s.float()).real)*torch.fft.fft2(F1_9_s.float())))))
       F1_9 = torch.add(F1_9_s, F1_9_f)

       F_out = self.out(self.reduce(torch.cat((F1_3,F1_5,F1_7,F1_9,F1_input),1)) + F1_input )

       return F_out

class DRP_1(nn.Module): # DRP (Dual-domain Reverse Parser)
    def __init__(self, in_channels, mid_channels):
        super(DRP_1, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels), nn.ReLU(True)
        )

        self.out = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, kernel_size=3, padding=1), nn.BatchNorm2d(mid_channels),nn.ReLU(True),
            nn.Conv2d(mid_channels, 1, kernel_size=1)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),nn.ReLU(True),
        )

        self.weight = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 16, 1, bias=True),
            nn.BatchNorm2d(in_channels // 16),
            nn.ReLU(True),
            nn.Conv2d(in_channels // 16, in_channels, 1, bias=True),
            nn.Sigmoid())

        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(in_channels)

    def forward(self, X, prior_cam):
        prior_cam = F.interpolate(prior_cam, size=X.size()[2:], mode='bilinear',align_corners=True)

        FI  = X

        yt = self.conv(torch.cat([FI, prior_cam.expand(-1, X.size()[1], -1, -1)], dim=1))

        yt_s = self.conv3(yt)
        yt_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(yt.float()).real)*torch.fft.fft2(yt.float())))))
        yt_out = torch.add(yt_s,yt_f)

        r_prior_cam_f = torch.abs(torch.fft.fft2(prior_cam))
        r_prior_cam_f = -1 * (torch.sigmoid(r_prior_cam_f)) + 1
        r_prior_cam_s = -1 * (torch.sigmoid(prior_cam)) + 1
        r_prior_cam = r_prior_cam_s + r_prior_cam_f

        y_ra = r_prior_cam.expand(-1, X.size()[1], -1, -1).mul(FI)

        out = torch.cat([y_ra, yt_out], dim=1)  # 2,128,48,48

        y = self.out(out)
        y = y + prior_cam
        return y

class DRP_2(nn.Module): # DRP (Dual-domain Reverse Parser)
    def __init__(self, in_channels, mid_channels):
        super(DRP_2, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),nn.ReLU(True),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),nn.ReLU(True),
        )

        self.out = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, kernel_size=3, padding=1), nn.BatchNorm2d(mid_channels),nn.ReLU(True),
            nn.Conv2d(mid_channels, 1, kernel_size=1)
        )

        self.weight = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 16, 1, bias=True),
            nn.BatchNorm2d(in_channels // 16),
            nn.ReLU(True),
            nn.Conv2d(in_channels // 16, in_channels, 1, bias=True),
            nn.Sigmoid())

        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(True)

    def forward(self, X, x1, prior_cam):
        prior_cam = F.interpolate(prior_cam, size=X.size()[2:], mode='bilinear',align_corners=True)
        x1_prior_cam = F.interpolate(x1, size=X.size()[2:], mode='bilinear', align_corners=True)
        FI = X

        yt = self.conv(torch.cat([FI, prior_cam.expand(-1, X.size()[1], -1, -1), x1_prior_cam.expand(-1, X.size()[1], -1, -1)],dim=1))

        yt_s = self.conv3(yt)
        yt_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(yt.float()).real) * torch.fft.fft2(yt.float())))))
        yt_out = torch.add(yt_s, yt_f)

        r_prior_cam_f = torch.abs(torch.fft.fft2(prior_cam))
        r_prior_cam_f = -1 * (torch.sigmoid(r_prior_cam_f)) + 1
        r_prior_cam_s = -1 * (torch.sigmoid(prior_cam)) + 1
        r_prior_cam = r_prior_cam_s + r_prior_cam_f

        r1_prior_cam_f = torch.abs(torch.fft.fft2(x1_prior_cam))
        r1_prior_cam_f = -1 * (torch.sigmoid(r1_prior_cam_f)) + 1
        r1_prior_cam_s = -1 * (torch.sigmoid(x1_prior_cam)) + 1
        r1_prior_cam = r1_prior_cam_s + r1_prior_cam_f

        r_prior_cam = r_prior_cam + r1_prior_cam

        y_ra = r_prior_cam.expand(-1, X.size()[1], -1, -1).mul(FI)

        out = torch.cat([y_ra, yt_out], dim=1)

        y = self.out(out)
        y = y + prior_cam + x1_prior_cam
        return y

class DRP_3(nn.Module): # DRP (Dual-domain Reverse Parser)
    def __init__(self, in_channels, mid_channels):
        super(DRP_3, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),nn.ReLU(True),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1), nn.BatchNorm2d(in_channels),nn.ReLU(True),
        )

        self.out = nn.Sequential(
            nn.Conv2d(in_channels * 2, mid_channels, kernel_size=3, padding=1), nn.BatchNorm2d(mid_channels),nn.ReLU(True),
            nn.Conv2d(mid_channels, 1, kernel_size=1)
        )

        self.weight = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 16, 1, bias=True),
            nn.BatchNorm2d(in_channels // 16),
            nn.ReLU(True),
            nn.Conv2d(in_channels // 16, in_channels, 1, bias=True),
            nn.Sigmoid())

        self.norm = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(True)

    def forward(self, X, x1,x2, prior_cam):
        prior_cam = F.interpolate(prior_cam, size=X.size()[2:], mode='bilinear',align_corners=True)  #
        x1_prior_cam = F.interpolate(x1, size=X.size()[2:], mode='bilinear', align_corners=True)
        x2_prior_cam = F.interpolate(x2, size=X.size()[2:], mode='bilinear', align_corners=True)
        FI = X

        yt = self.conv(torch.cat([FI, prior_cam.expand(-1, X.size()[1], -1, -1), x1_prior_cam.expand(-1, X.size()[1], -1, -1),x2_prior_cam.expand(-1, X.size()[1], -1, -1)],dim=1))

        yt_s = self.conv3(yt)
        yt_f = self.relu(self.norm(torch.abs(torch.fft.ifft2(self.weight(torch.fft.fft2(yt.float()).real) * torch.fft.fft2(yt.float())))))
        yt_out = torch.add(yt_s, yt_f)

        r_prior_cam_f = torch.abs(torch.fft.fft2(prior_cam))
        r_prior_cam_f = -1 * (torch.sigmoid(r_prior_cam_f)) + 1
        r_prior_cam_s = -1 * (torch.sigmoid(prior_cam)) + 1
        r_prior_cam = r_prior_cam_s + r_prior_cam_f

        r1_prior_cam_f = torch.abs(torch.fft.fft2(x1_prior_cam))
        r1_prior_cam_f = -1 * (torch.sigmoid(r1_prior_cam_f)) + 1
        r1_prior_cam_s = -1 * (torch.sigmoid(x1_prior_cam)) + 1
        r1_prior_cam1 = r1_prior_cam_s + r1_prior_cam_f

        r2_prior_cam_f = torch.abs(torch.fft.fft2(x2_prior_cam))
        r2_prior_cam_f = -1 * (torch.sigmoid(r2_prior_cam_f)) + 1
        r2_prior_cam_s = -1 * (torch.sigmoid(x2_prior_cam)) + 1
        r1_prior_cam2 = r2_prior_cam_s + r2_prior_cam_f

        r_prior_cam = r_prior_cam + r1_prior_cam1 + r1_prior_cam2

        y_ra = r_prior_cam.expand(-1, X.size()[1], -1, -1).mul(FI)

        out = torch.cat([y_ra, yt_out], dim=1)

        y = self.out(out)

        y = y + prior_cam + x1_prior_cam + x2_prior_cam

        return y























