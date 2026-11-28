
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys

from model.ISTDUNet.vmamba import VSSBlock
import clip

sys.path.append('/home/LYH/gpu03data/BasicIRSTD-ori/')

# =========================================================
# Encoder integrated from encoder.py
# =========================================================
class DropPath(nn.Module):
    """Simplified DropPath (stochastic depth)."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or (not self.training):
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        mask.floor_()
        return x / keep * mask


def conv_bn_relu(in_ch, out_ch, k=3, s=1, p=None, d=1):
    if p is None:
        p = (k // 2) * d
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, dilation=d, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class Res_block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = None

    def forward(self, x):
        residual = x if self.shortcut is None else self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + residual
        out = self.relu(out)
        return out


class PConv(nn.Module):
    def __init__(self, dim: int, n_div: int = 4):
        super().__init__()
        assert n_div >= 2
        self.dim_conv = dim // n_div
        self.dim_pass = dim - self.dim_conv
        self.partial_conv3 = nn.Conv2d(self.dim_conv, self.dim_conv, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = torch.split(x, [self.dim_conv, self.dim_pass], dim=1)
        x1 = self.partial_conv3(x1)
        return torch.cat([x1, x2], dim=1)


class DWConvFFNBranch(nn.Module):
    def __init__(self, dim, expand_ratio=2.0, eps=1e-6):
        super().__init__()
        hidden_dim = int(dim * expand_ratio)
        self.ln = nn.LayerNorm(dim, eps=eps)

        self.pw1 = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(hidden_dim),
        )
        self.dw = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1, padding=1,
                      groups=hidden_dim, bias=False),
            nn.GELU(),
            nn.BatchNorm2d(hidden_dim),
        )
        self.pw2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x_bhwc):
        y = self.ln(x_bhwc)
        y = y.permute(0, 3, 1, 2).contiguous()

        y = self.pw1(y)
        y = y + self.dw(y)
        y = self.pw2(y)

        y = y.permute(0, 2, 3, 1).contiguous()
        return y


class GFEB(nn.Module):
    """
    Global Feature Enhancement Block:
    BCHW -> BHWC -> VSSBlock -> PConvBranch -> BCHW
    """
    def __init__(self, dim: int, d_state: int = 16, attn_drop: float = 0.0, drop_path: float = 0.0, n_div: int = 4):
        super().__init__()
        self.vss = VSSBlock(
            hidden_dim=dim,
            attn_drop_rate=attn_drop,
            drop_path=drop_path,
            d_state=d_state,
        )
        self.local_branch = DWConvFFNBranch(dim=dim, expand_ratio=2.0)
        self.dp = DropPath(drop_path) if drop_path and drop_path > 0 else nn.Identity()

    def forward(self, x_bchw: torch.Tensor) -> torch.Tensor:
        x = x_bchw.permute(0, 2, 3, 1).contiguous()
        x = self.vss(x)
        x = x + self.dp(self.local_branch(x))
        x = x.permute(0, 3, 1, 2).contiguous()
        return x

class TextGuidedDPMSEFuse(nn.Module):
    def __init__(self, channels: int, text_dim: int = 512, reduction: int = 4, k_spatial: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 1)
        assert k_spatial % 2 == 1

        # 文本双门控
        self.text_mlp = nn.Sequential(
            nn.Linear(text_dim, text_dim * 2),
            nn.LeakyReLU(inplace=True),
            nn.Linear(text_dim * 2, channels * 2)
        )

        # -------- BMRF interaction part --------
        # local -> spatial gate -> global
        self.sa_conv = nn.Conv2d(2, 1, kernel_size=k_spatial, padding=k_spatial // 2, bias=False)

        # global -> channel gate -> local
        self.g_expand = nn.Conv2d(channels, channels, 1, bias=False)
        self.g_dw3 = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.g_dw5 = nn.Conv2d(channels, channels, 5, 1, 2, groups=channels, bias=False)

        self.g_gate = nn.Sequential(
            nn.Conv2d(3 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, local_feat, global_feat, text_embed):
        # ===== 1) BMRF 交互部分 =====
        avg_c = local_feat.mean(1, keepdim=True)
        max_c = local_feat.amax(1, keepdim=True)
        S = torch.sigmoid(self.sa_conv(torch.cat([avg_c, max_c], dim=1)))
        Gs = global_feat * S

        y1 = self.g_expand(Gs)
        y3 = self.g_dw3(y1)
        y5 = self.g_dw5(y1)
        g_w = self.g_gate(torch.cat([y1, y3, y5], dim=1))
        Lc = local_feat * g_w

        # 残差回加，只保留到这里
        Lr = Lc + local_feat
        Gr = Gs

        # ===== 2) 文本调制 Lr / Gr =====
        b = local_feat.shape[0]
        g_l, g_g = self.text_mlp(text_embed).view(b, -1, 1, 1).chunk(2, dim=1)

        Lr = Lr * (1 +  g_l)
        Gr = Gr * (1 +  g_g)

        # ===== 3) 融合 =====
        out = Lr + Gr
        return out
    
class Down(nn.Module):
    """
    Replace original ResNetCt encoder with encoder.py dual-branch encoder.
    Keep output interface identical to Text.py: return x1,x2,x3,x4 with channels 64/128/256/512.
    """
    def __init__(self,
                 inp_num=1,
                 dims=(64, 128, 256, 512),
                 mamba_depths=(1, 1, 1, 1),
                 d_state=16,
                 attn_drop=0.0,
                 drop_path=0.0,
                 n_div=4,
                 **kwargs):
        super(Down, self).__init__()
        c1, c2, c3, c4 = dims
        self.pool = nn.MaxPool2d(2, 2)

        self.stem = nn.Sequential(
            conv_bn_relu(inp_num, c1, k=3, s=1),
            conv_bn_relu(c1, c1, k=1, s=1, p=0),
        )

        self.cnn1 = Res_block(c1, c1, 1)
        self.cnn2 = Res_block(c1, c2, 1)
        self.cnn3 = Res_block(c2, c3, 1)
        self.cnn4 = Res_block(c3, c4, 1)

        def make_mamba_stage(dim: int, depth: int):
            depth = max(int(depth), 1)
            return nn.Sequential(*[
                GFEB(dim=dim, d_state=d_state, attn_drop=attn_drop, drop_path=drop_path, n_div=n_div)
                for _ in range(depth)
            ])

        d1, d2, d3, d4 = (list(mamba_depths) + [1, 1, 1, 1])[:4]
        self.m1 = make_mamba_stage(c1, d1)
        self.m_down12 = conv_bn_relu(c1, c2, k=3, s=2)
        self.m2 = make_mamba_stage(c2, d2)
        self.m_down23 = conv_bn_relu(c2, c3, k=3, s=2)
        self.m3 = make_mamba_stage(c3, d3)
        self.m_down34 = conv_bn_relu(c3, c4, k=3, s=2)
        self.m4 = make_mamba_stage(c4, d4)

        self.fuse1 = TextGuidedDPMSEFuse(c1, text_dim=512, reduction=4)
        self.fuse2 = TextGuidedDPMSEFuse(c2, text_dim=512, reduction=4)
        self.fuse3 = TextGuidedDPMSEFuse(c3, text_dim=512, reduction=4)
        self.fuse4 = TextGuidedDPMSEFuse(c4, text_dim=512, reduction=4)

    def forward(self, x, text):
        x = self.stem(x)

        x1 = self.cnn1(x)
        m1 = self.m1(x)
        f1 = self.fuse1(x1, m1, text)

        x2 = self.cnn2(self.pool(x1))
        m2 = self.m2(self.m_down12(m1))
        f2 = self.fuse2(x2, m2, text)

        x3 = self.cnn3(self.pool(x2))
        m3 = self.m3(self.m_down23(m2))
        f3 = self.fuse3(x3, m3, text)

        x4 = self.cnn4(self.pool(x3))
        m4 = self.m4(self.m_down34(m3))
        f4 = self.fuse4(x4, m4, text)

        return f1, f2, f3, f4


# =========================================================
# Original Text.py decoder modules kept unchanged
# =========================================================
class FeatureWiseAffine(nn.Module):
    def __init__(self, in_channels, out_channels, use_affine_level=True):
        super(FeatureWiseAffine, self).__init__()
        self.use_affine_level = use_affine_level
        self.MLP = nn.Sequential(
            nn.Linear(in_channels, in_channels * 2),
            nn.LeakyReLU(),
            nn.Linear(in_channels * 2, out_channels * (1 + self.use_affine_level))
        )

    def forward(self, x, text_embed):
        batch = x.shape[0]
        if self.use_affine_level:
            gamma, beta = self.MLP(text_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
            x = (1 + gamma) * x + beta
        return x


class UPCt_each(nn.Module):
    def __init__(self, in_channels, out_channels, normLayer=nn.BatchNorm2d, activate=nn.ReLU):
        super(UPCt_each, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            normLayer(out_channels),
            activate()
        )

    def forward(self, x):
        out = self.conv(x)
        out = F.interpolate(out, scale_factor=2, mode='bilinear', align_corners=False)
        return out


class Head(nn.Module):
    def __init__(self, inpChannel, oupChannel, normLayer=nn.BatchNorm2d, activate=nn.ReLU):
        super(Head, self).__init__()
        interChannel = inpChannel // 4
        self.head = nn.Sequential(
            nn.Conv2d(inpChannel, interChannel, kernel_size=3, padding=1, bias=False),
            normLayer(interChannel),
            activate(),
            nn.Conv2d(interChannel, oupChannel, kernel_size=1, padding=0, bias=True)
        )

    def forward(self, x):
        return self.head(x)


class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.bottleneck_channels = int(dim // 4)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv3x3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv5x5 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2, groups=hidden_features, bias=bias)
        self.relu3 = nn.ReLU()
        self.relu5 = nn.ReLU()
        self.project_out = nn.Conv2d(hidden_features * 2, dim, kernel_size=1, bias=bias)
        self.topdown = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(dim, self.bottleneck_channels, 1, 1, 0),
            nn.BatchNorm2d(self.bottleneck_channels),
            nn.ReLU(True),
            nn.Conv2d(self.bottleneck_channels, dim, 1, 1, 0),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )

    def forward(self, x):
        x_3, x_5 = self.project_in(x).chunk(2, dim=1)
        x1_3 = self.relu3(self.dwconv3x3(x_3))
        x1_5 = self.relu5(self.dwconv5x5(x_5))
        x_new = torch.cat([x1_3, x1_5], dim=1)
        x_new = self.project_out(x_new)
        x_weight = self.topdown(x_new)
        return x_new * x_weight + x


class AsymBiChaFuse(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias, text_channel=512):
        super(AsymBiChaFuse, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.bottleneck_channels = int(dim // 4)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv3x3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, groups=hidden_features, bias=bias)
        self.dwconv5x5 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2, groups=hidden_features, bias=bias)
        self.relu3 = nn.ReLU()
        self.relu5 = nn.ReLU()
        self.project_out = nn.Conv2d(hidden_features * 2, dim, kernel_size=1, bias=bias)
        self.topdown = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(dim, self.bottleneck_channels, 1, 1, 0),
            nn.BatchNorm2d(self.bottleneck_channels),
            nn.ReLU(True),
            nn.Conv2d(self.bottleneck_channels, dim, 1, 1, 0),
            nn.BatchNorm2d(dim),
            nn.Sigmoid(),
        )
        self.MLP = nn.Sequential(
            nn.Linear(text_channel, text_channel * 2),
            nn.LeakyReLU(),
            nn.Linear(text_channel * 2, dim * 2)
        )
        self.bottomup = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=self.bottleneck_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(self.bottleneck_channels, momentum=0.9),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=self.bottleneck_channels, out_channels=dim, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(dim, momentum=0.9),
            nn.Sigmoid()
        )
        self.post = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1, dilation=1),
            nn.BatchNorm2d(dim, momentum=0.9),
            nn.ReLU(inplace=True)
        )

    def forward(self, x_l, x_h, text_embed):
        batch = x_l.shape[0]
        gamma, beta = self.MLP(text_embed).view(batch, -1, 1, 1).chunk(2, dim=1)
        x_l = (1 + gamma) * x_l
        x_h = (1 + beta) * x_h
        x_3, x_5 = self.project_in(x_l).chunk(2, dim=1)
        x1_3 = self.relu3(self.dwconv3x3(x_3))
        x1_5 = self.relu5(self.dwconv5x5(x_5))
        x_new = torch.cat([x1_3, x1_5], dim=1)
        x_new = self.project_out(x_new)
        x_l_weight = self.bottomup(x_new)
        x_l_new = x_new * x_l_weight
        x_h_new_weight = self.topdown(x_h)
        x_h_new = x_h * x_h_new_weight
        x_fusion = x_l_new + x_h_new
        return x_l + x_h + x_fusion


class ISTDU_Net_Text_DualTextv005(nn.Module):
    def __init__(self, model_clip):
        super(ISTDU_Net_Text_DualTextv005, self).__init__()
        self.model_clip = model_clip
        self.model_clip.eval()
        self.encoder = None
        self.decoder = None

        # Use integrated dual-branch encoder from encoder.py
        self.down = Down(inp_num=1, dims=(64, 128, 256, 512))
        self.headSeg = Head(inpChannel=64, oupChannel=1)

        self.up1 = UPCt_each(in_channels=512, out_channels=256)
        self.up2 = UPCt_each(in_channels=256, out_channels=128)
        self.up3 = UPCt_each(in_channels=128, out_channels=64)

        self.text_image_1 = FeatureWiseAffine(in_channels=512, out_channels=256)
        self.text_image_2 = FeatureWiseAffine(in_channels=512, out_channels=128)
        self.text_image_3 = FeatureWiseAffine(in_channels=512, out_channels=64)

        self.Fusion_1 = FeedForward(512, ffn_expansion_factor=2.66, bias=False)
        self.Fusion_2 = AsymBiChaFuse(256, ffn_expansion_factor=2.66, bias=False)
        self.Fusion_3 = AsymBiChaFuse(128, ffn_expansion_factor=2.66, bias=False)
        self.Fusion_4 = AsymBiChaFuse(64, ffn_expansion_factor=2.66, bias=False)

    def forward(self, x, text):
        text = self.get_text_feature(text)
        x1, x2, x3, x4 = self.down(x, text)
        x4 = self.Fusion_1(x4)

        out_3 = self.up1(x4)
        out_3 = self.Fusion_2(x3, out_3, text)
        out_3 = self.text_image_1(out_3, text)

        out_2 = self.up2(out_3)
        out_2 = x2 + out_2
        out_2 = self.Fusion_3(x2, out_2, text)
        out_2 = self.text_image_2(out_2, text)

        out_1 = self.up3(out_2)
        out_1 = self.Fusion_4(x1, out_1, text)
        out_1 = self.text_image_3(out_1, text)

        seg_out = torch.sigmoid(self.headSeg(out_1))
        return seg_out

    def get_text_feature(self, text):
        with torch.no_grad():
            text_feature = self.model_clip.encode_text(text).float()
        return text_feature


if __name__ == '__main__':
    device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
    clip_model, preprocess = clip.load('ViT-B/32', device=device)
    print('clip加载完成')

    image_input = torch.rand((3, 1, 512, 512), device=device)
    text_input = torch.rand((3, 512), device=device)

    model = ISTDU_Net_Text_DualTextv005(clip_model).to(device)
    output = model(image_input, text_input)
    print('Model output shape:', output.shape)
    pytorch_total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Total_params: {}'.format(pytorch_total_params))
    print('Total_params: {:.2f}M'.format(pytorch_total_params / 1_000_000))
