import torch
import torch.nn as nn
import torch.nn.functional as F


def conv(batch_norm, in_planes, out_planes, kernel_size=3, stride=1):
    if batch_norm:
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size,
                      stride=stride, padding=(kernel_size - 1) // 2, bias=False),
            nn.BatchNorm2d(out_planes),
            nn.ReLU(inplace=True)
        )
    else:
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size,
                      stride=stride, padding=(kernel_size - 1) // 2, bias=True),
            nn.ReLU(inplace=True)

        )

def soft_deconv(in_planes, out_planes, upsample_mode='bilinear'):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode=upsample_mode),
        nn.Conv2d(in_planes, out_planes, kernel_size=3,
                  stride=1, padding=1, bias=False),
        nn.ReLU(inplace=True)
    )


def deconv(in_planes, out_planes):
    return nn.Sequential(
        nn.ConvTranspose2d(in_planes, out_planes, kernel_size=4,
                           stride=2, padding=1, bias=True),
        nn.LeakyReLU(0.1, inplace=True)
    )

def predict_flow(in_planes, out_planes):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)

def align_to(x, ref):
    return F.interpolate(x, size=(ref.size(2), ref.size(3)),
                         mode='bilinear', align_corners=False)
# -------------------------------
# PhyCM 网络（生成光流 w）
# -------------------------------
class PhyCM(nn.Module):
    def __init__(self, configs, upsample_mode='bilinear'):
        super().__init__()
        batch_norm = configs.Phy_is_batch_norm
        self.input_channels = configs.Phy_input_channels
        self.output_channels = configs.Phy_output_channels
        self.upsample_mode = upsample_mode
        
        self.conv1 = conv(batch_norm, self.input_channels, 32, kernel_size=3, stride=2)
        self.conv2 = conv(batch_norm, 32, 64, kernel_size=3, stride=2)
        self.conv3 = conv(batch_norm, 64, 128, kernel_size=3, stride=2)
        self.conv3_1 = conv(batch_norm, 128, 128, kernel_size=3)
        self.conv4 = conv(batch_norm, 128, 256, kernel_size=3, stride=2)
        self.conv4_1 = conv(batch_norm, 256, 256, kernel_size=3)
        self.conv5 = conv(batch_norm, 256, 512, stride=2)
        self.conv5_1 = conv(batch_norm, 512, 512)

        if upsample_mode == 'deconv':
            self.deconv4 = deconv(1024, 256)
            self.deconv3 = deconv(768, 128)
            self.deconv2 = deconv(384, 64)
            self.deconv1 = deconv(192, 32)
            self.deconv0 = deconv(96, 16)
        else:
            self.deconv4 = soft_deconv(512, 256, upsample_mode=upsample_mode)
            self.deconv3 = soft_deconv(512, 128, upsample_mode=upsample_mode)
            self.deconv2 = soft_deconv(256, 64, upsample_mode=upsample_mode)
            self.deconv1 = soft_deconv(128, 32, upsample_mode=upsample_mode)
            self.deconv0 = soft_deconv(64, 16, upsample_mode=upsample_mode)

        self.predict_flow0 = predict_flow(16 + self.input_channels, self.output_channels)
        
        # self.conv1 = conv(batch_norm, self.input_channels, 64, kernel_size=3, stride=2)
        # self.conv2 = conv(batch_norm, 64, 128, kernel_size=3, stride=2)
        # self.conv3 = conv(batch_norm, 128, 256, kernel_size=3, stride=2)
        # self.conv3_1 = conv(batch_norm, 256, 256, kernel_size=3)
        # self.conv4 = conv(batch_norm, 256, 512, kernel_size=3, stride=2)
        # self.conv4_1 = conv(batch_norm, 512, 512, kernel_size=3)
        # self.conv5 = conv(batch_norm, 512, 1024, stride=2)
        # self.conv5_1 = conv(batch_norm, 1024, 1024)

        # if upsample_mode == 'deconv':
        #     self.deconv4 = deconv(1024, 256)
        #     self.deconv3 = deconv(768, 128)
        #     self.deconv2 = deconv(384, 64)
        #     self.deconv1 = deconv(192, 32)
        #     self.deconv0 = deconv(96, 16)
        # else:
        #     self.deconv4 = soft_deconv(1024, 256, upsample_mode=upsample_mode)
        #     self.deconv3 = soft_deconv(768, 128, upsample_mode=upsample_mode)
        #     self.deconv2 = soft_deconv(384, 64, upsample_mode=upsample_mode)
        #     self.deconv1 = soft_deconv(192, 32, upsample_mode=upsample_mode)
        #     self.deconv0 = soft_deconv(96, 16, upsample_mode=upsample_mode)

        # self.predict_flow0 = predict_flow(16 + self.input_channels, self.output_channels)

    def forward(self, x):
        out_conv1 = self.conv1(x)
        # print("out_conv1.shape",out_conv1.shape)
        out_conv2 = self.conv2(out_conv1)
        # print("out_conv2.shape",out_conv2.shape)
        out_conv3 = self.conv3_1(self.conv3(out_conv2))
        # print("out_conv3.shape",out_conv3.shape)
        out_conv4 = self.conv4_1(self.conv4(out_conv3))
        # print("out_conv4.shape",out_conv4.shape)
        out_conv5 = self.conv5_1(self.conv5(out_conv4))
        # print("out_conv5.shape",out_conv5.shape)
        
        out_deconv4 = align_to(self.deconv4(out_conv5), out_conv4)
        # print("out_deconv4.shape",out_deconv4.shape)
        concat4 = torch.cat((out_conv4, out_deconv4), dim=1)

        out_deconv3 = align_to(self.deconv3(concat4), out_conv3)
        # print("out_deconv3.shape",out_deconv3.shape)
        concat3 = torch.cat((out_conv3, out_deconv3), dim=1)

        out_deconv2 = align_to(self.deconv2(concat3), out_conv2)
        # print("out_deconv2.shape",out_deconv2.shape)
        concat2 = torch.cat((out_conv2, out_deconv2), dim=1)

        out_deconv1 = align_to(self.deconv1(concat2), out_conv1)
        # print("out_deconv1.shape",out_deconv1.shape)
        concat1 = torch.cat((out_conv1, out_deconv1), dim=1)

        out_deconv0 = align_to(self.deconv0(concat1), x)
        # print("out_deconv0.shape",out_deconv0.shape)
        concat0 = torch.cat((x, out_deconv0), dim=1)
        # print("concat0.shape",concat0.shape)

        flow0 = self.predict_flow0(concat0)
        # print("flow0.shape",flow0.shape)
        return flow0
    

class DenseGridGen(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.H = int((configs.seq_len - configs.patch_len) / configs.stride + 2)
        self.W = configs.d_model
        # 预先生成固定网格
        g0 = torch.linspace(-1, 1, self.H).unsqueeze(0).repeat(self.W, 1)  # [W, H]
        g1 = torch.linspace(-1, 1, self.W).unsqueeze(1).repeat(1, self.H)  # [W, H]
        grid = torch.stack([g0.T, g1.T], dim=-1)  # [H, W, 2]
        self.register_buffer('grid', grid)  # [H, W, 2]

    def forward(self, x):
        # x: [B,C,H,W]
        x = x.transpose(1, 2).transpose(2, 3)  # [B,H,W,C]
        bgrid = self.grid.unsqueeze(0).expand(x.size(0), -1, -1, -1)  # [B,H,W,2]
        return bgrid - x
    

class BilinearWarpingScheme(nn.Module):
    def __init__(self, configs,padding_mode='zeros'):
        super().__init__()
        self.grid = DenseGridGen(configs)
        self.padding_mode = padding_mode

    def forward(self, im, w):
        return F.grid_sample(im, self.grid(w), padding_mode=self.padding_mode, mode='bilinear')
        
class DiffusionModule(nn.Module):
    def __init__(self, input_dim, diffusion_coeff=0.1):
        super().__init__()
        self.input_dim = input_dim
        # Laplacian kernel for diffusion
        laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32) * diffusion_coeff
        laplacian = laplacian.view(1, 1, 3, 3).repeat(input_dim, 1, 1, 1)
        self.conv = nn.Conv2d(input_dim, input_dim, kernel_size=3, padding=1, bias=False)
        self.conv.weight = nn.Parameter(laplacian, requires_grad=False)  # Fixed Laplacian
    
    def forward(self, x):
        return x + self.conv(x)  # u_t + D * Laplacian(u_t)    

class SST_Phy(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.PhyCM = PhyCM(configs)
        self.wrap = BilinearWarpingScheme(configs)
        self.diffusion = DiffusionModule(input_dim=configs.Phy_input_channels, diffusion_coeff=0.1)
        self.downconv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=1, kernel_size=3, stride=1,padding=1),
            nn.GroupNorm(1, 1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        # x: [B,L,C,H,W]
        # (B, 1, L, N) <=> (B, 1, H, W) 
        # x = x.reshape(x.shape[0], x.shape[1], x.shape[4], x.shape[4])
        w = self.PhyCM(x)  # 光流预测
        im = self.wrap(x[:, -1].unsqueeze(1), w)
        output = self.downconv(self.diffusion(im))
        return output  # [B, output_channels, H', W']