import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.kan import KAN  # Assuming pip install efficient-kan; alternative: from kan import KAN from pykan
import math
# Helper functions (unchanged from your code)
def conv(batch_norm, in_channels, out_channels, kernel_size=3, stride=1):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=1, bias=not batch_norm)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)

def deconv(in_channels, out_channels):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
        nn.LeakyReLU(0.2, inplace=True)
    )

def soft_deconv(in_channels, out_channels, upsample_mode='bilinear'):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=True if upsample_mode == 'bilinear' else None),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.LeakyReLU(0.2, inplace=True)
    )

def predict_flow(in_channels, out_channels):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)

def align_to(x, ref):
    """
    Resize x to match ref's spatial dimensions (ref.shape[2:]) using bilinear interpolation.
    Handles complex tensors by interpolating real and imaginary parts separately.
    
    Args:
        x (torch.Tensor): Input tensor, complex ([bs, channels, h, w], torch.complex64)
        ref (torch.Tensor): Reference tensor, complex or real ([bs, channels', h', w'])
    
    Returns:
        torch.Tensor: Resized x, same type as input (complex64 if x is complex)
    """
    if x.is_complex():
        # Interpolate real and imaginary parts separately
        x_real = F.interpolate(x.real, size=ref.shape[2:], mode='bilinear', align_corners=True)
        x_imag = F.interpolate(x.imag, size=ref.shape[2:], mode='bilinear', align_corners=True)
        return torch.complex(x_real, x_imag)
    else:
        # Fallback for real-valued inputs
        return F.interpolate(x, size=ref.shape[2:], mode='bilinear', align_corners=True)
    
# def align_to(x, ref):
#     return F.interpolate(x, size=ref.shape[2:], mode='bilinear', align_corners=True)

# Define KAN-based Conv and Deconv layers for physics-guided replacement
class KANConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, grid_size=5, spline_order=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)  # Initial conv for feature extraction
        self.kan = KAN([out_channels, out_channels])  # KAN for nonlinear, interpretable activation per channel
        self.grid_size = grid_size
        self.spline_order = spline_order

    def forward(self, x):
        x = self.conv(x)
        b, c, h, w = x.shape
        x = x.view(b, c, h * w).transpose(1, 2)  # Flatten spatial dims for KAN
        x = self.kan(x)  # Apply KAN (spline-based, physics-friendly)
        return x.transpose(1, 2).view(b, c, h, w)  # Reshape back

class KANDeconv2d(nn.Module):
    def __init__(self, in_channels, out_channels, upsample_mode='bilinear', grid_size=5, spline_order=3):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=True if upsample_mode == 'bilinear' else None)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.kan = KAN([out_channels, out_channels])  # KAN for post-upsamples
        self.grid_size = grid_size
        self.spline_order = spline_order

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        b, c, h, w = x.shape
        x = x.view(b, c, h * w).transpose(1, 2)
        x = self.kan(x)
        return x.transpose(1, 2).view(b, c, h, w)
    
# Define KAN-based Conv for complex value in frequency domain
class ComplexKANConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, grid_size=5, spline_order=3):
        super().__init__()
        # Separate real and imaginary convolutions
        self.conv_re = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.conv_im = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.complex64))  # Complex bias
        self.kan = KAN([out_channels, out_channels])  # KAN remains real-valued
        self.grid_size = grid_size
        self.spline_order = spline_order

    def forward(self, x):
        # x: [bs, channels, h, w], complex
        real = self.conv_re(x.real) - self.conv_im(x.imag)
        imag = self.conv_re(x.imag) + self.conv_im(x.real)
        x = torch.complex(real, imag) + self.bias.view(1, -1, 1, 1)
        # Apply KAN to real and imaginary parts separately
        b, c, h, w = x.shape
        x_real = x.real.view(b, c, h * w).transpose(1, 2)
        x_imag = x.imag.view(b, c, h * w).transpose(1, 2)
        x_real = self.kan(x_real).transpose(1, 2).view(b, c, h, w)
        x_imag = self.kan(x_imag).transpose(1, 2).view(b, c, h, w)
        return torch.complex(x_real, x_imag)
    
class ComplexKANDeconv2d(nn.Module):
    def __init__(self, in_channels, out_channels, upsample_mode='bilinear', grid_size=5, spline_order=3):
        super().__init__()
        # nn.Upsample supports complex tensors (interpolates real/imag separately)
        self.upsample = nn.Upsample(scale_factor=2, mode=upsample_mode, align_corners=True if upsample_mode == 'bilinear' else None)
        # Separate real and imaginary convolutions (replaces nn.Conv2d)
        self.conv_re = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv_im = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels, dtype=torch.complex64))  # Complex bias
        self.kan = KAN([out_channels, out_channels])  # KAN remains real-valued
        self.grid_size = grid_size
        self.spline_order = spline_order

    def forward(self, x):
        # x: [bs, channels, h, w], complex
        x = self.upsample(x)  # Upsample works on complex
        # Complex convolution
        real = self.conv_re(x.real) - self.conv_im(x.imag)
        imag = self.conv_re(x.imag) + self.conv_im(x.real)
        x = torch.complex(real, imag) + self.bias.view(1, -1, 1, 1)
        # Apply KAN to real and imaginary parts separately
        b, c, h, w = x.shape
        x_real = x.real.view(b, c, h * w).transpose(1, 2)
        x_imag = x.imag.view(b, c, h * w).transpose(1, 2)
        x_real = self.kan(x_real).transpose(1, 2).view(b, c, h, w)
        x_imag = self.kan(x_imag).transpose(1, 2).view(b, c, h, w)
        return torch.complex(x_real, x_imag)
    
# FrePhyCM    
class FreqPhyCM(nn.Module):
    def __init__(self, configs, upsample_mode='bilinear'):
        super().__init__()
        self.input_channels = configs.Phy_input_channels
        self.output_channels = configs.Phy_output_channels
        self.grid_size = configs.grid_size
        self.spline_order = configs.spline_order
        

        # Encoder: Use ComplexKANConv2d
        self.conv1 = ComplexKANConv2d(self.input_channels, 32, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv2 = ComplexKANConv2d(32, 64, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv3 = ComplexKANConv2d(64, 128, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv3_1 = ComplexKANConv2d(128, 128, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv4 = ComplexKANConv2d(128, 256, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv4_1 = ComplexKANConv2d(256, 256, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv5 = ComplexKANConv2d(256, 512, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv5_1 = ComplexKANConv2d(512, 512, grid_size=self.grid_size, spline_order=self.spline_order)

        # Decoder: Real-valued (post-IFFT)
        self.deconv4 = ComplexKANDeconv2d(512, 256, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
        self.deconv3 = ComplexKANDeconv2d(512, 128, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
        self.deconv2 = ComplexKANDeconv2d(256, 64, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
        self.deconv1 = ComplexKANDeconv2d(128, 32, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
        self.deconv0 = ComplexKANDeconv2d(64, 16, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)

        self.predict_flow0 = predict_flow(16 + self.input_channels, self.output_channels)

    def forward(self, x):
        out_conv1 = self.conv1(x)
        print("out_conv1.shape",out_conv1.shape)
        out_conv2 = self.conv2(out_conv1)
        print("out_conv2.shape",out_conv2.shape)
        out_conv3 = self.conv3_1(self.conv3(out_conv2))
        print("out_conv3.shape",out_conv3.shape)
        out_conv4 = self.conv4_1(self.conv4(out_conv3))
        print("out_conv4.shape",out_conv4.shape)
        out_conv5 = self.conv5_1(self.conv5(out_conv4))
        print("out_conv5.shape",out_conv5.shape)
        
        out_deconv4 = align_to(self.deconv4(out_conv5), out_conv4)
        print("out_deconv4.shape",out_deconv4.shape)
        concat4 = torch.cat((out_conv4, out_deconv4), dim=1)

        out_deconv3 = align_to(self.deconv3(concat4), out_conv3)
        print("out_deconv3.shape",out_deconv3.shape)
        concat3 = torch.cat((out_conv3, out_deconv3), dim=1)

        out_deconv2 = align_to(self.deconv2(concat3), out_conv2)
        print("out_deconv2.shape",out_deconv2.shape)
        concat2 = torch.cat((out_conv2, out_deconv2), dim=1)

        out_deconv1 = align_to(self.deconv1(concat2), out_conv1)
        print("out_deconv1.shape",out_deconv1.shape)
        concat1 = torch.cat((out_conv1, out_deconv1), dim=1)

        out_deconv0 = align_to(self.deconv0(concat1), x)
        print("out_deconv0.shape",out_deconv0.shape)
        concat0 = torch.cat((x, out_deconv0), dim=1)
        print("concat0.shape",concat0.shape)

        flow0 = self.predict_flow0(concat0)
        print("flow0.shape",flow0.shape)
        return flow0
# -------------------------------
# PhyCM 网络（生成光流 w） - Modified with KAN for physics guidance
# -------------------------------
class PhyCM(nn.Module):
    def __init__(self, configs, upsample_mode='bilinear'):
        super().__init__()
        batch_norm = configs.Phy_is_batch_norm
        self.input_channels = configs.enc_in
        self.output_channels = configs.enc_in
        self.upsample_mode = upsample_mode
        self.grid_size = configs.grid_size  # KAN hyperparam: grid for splines (tune for PDE accuracy)
        self.spline_order = configs.spline_order  # Higher for smoother functions
        
        # Encoder: Replace standard conv with KANConv2d for better functional fitting
        self.conv1 = KANConv2d(self.input_channels, 32, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv2 = KANConv2d(32, 64, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv3 = KANConv2d(64, 128, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv3_1 = KANConv2d(128, 128, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv4 = KANConv2d(128, 256, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv4_1 = KANConv2d(256, 256, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv5 = KANConv2d(256, 512, stride=2, grid_size=self.grid_size, spline_order=self.spline_order)
        self.conv5_1 = KANConv2d(512, 512, grid_size=self.grid_size, spline_order=self.spline_order)

        # Decoder: Use KANDeconv2d
        if upsample_mode == 'deconv':
            self.deconv4 = KANDeconv2d(512 + 512, 256, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)  # Adjusted for concat
            self.deconv3 = KANDeconv2d(256 + 256, 128, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv2 = KANDeconv2d(128 + 128, 64, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv1 = KANDeconv2d(64 + 64, 32, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv0 = KANDeconv2d(32 + 32, 16, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
        else:
            self.deconv4 = KANDeconv2d(512, 256, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv3 = KANDeconv2d(512, 128, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv2 = KANDeconv2d(256, 64, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv1 = KANDeconv2d(128, 32, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)
            self.deconv0 = KANDeconv2d(64, 16, upsample_mode=upsample_mode, grid_size=self.grid_size, spline_order=self.spline_order)

        self.predict_flow0 = predict_flow(16 + self.input_channels, self.output_channels)  # Keep simple, or replace with KAN if needed

    def forward(self, x):
        # Encoder path (same structure, now with KAN)
        out_conv1 = self.conv1(x)
        out_conv2 = self.conv2(out_conv1)
        out_conv3 = self.conv3_1(self.conv3(out_conv2))
        out_conv4 = self.conv4_1(self.conv4(out_conv3))
        out_conv5 = self.conv5_1(self.conv5(out_conv4))
        
        # Decoder path with skips
        out_deconv4 = align_to(self.deconv4(out_conv5), out_conv4)
        concat4 = torch.cat((out_conv4, out_deconv4), dim=1)

        out_deconv3 = align_to(self.deconv3(concat4), out_conv3)
        concat3 = torch.cat((out_conv3, out_deconv3), dim=1)

        out_deconv2 = align_to(self.deconv2(concat3), out_conv2)
        concat2 = torch.cat((out_conv2, out_deconv2), dim=1)

        out_deconv1 = align_to(self.deconv1(concat2), out_conv1)
        concat1 = torch.cat((out_conv1, out_deconv1), dim=1)

        out_deconv0 = align_to(self.deconv0(concat1), x)
        concat0 = torch.cat((x, out_deconv0), dim=1)

        flow0 = self.predict_flow0(concat0)
        return flow0

# DenseGridGen and BilinearWarpingScheme unchanged
class DenseGridGen(nn.Module):
    def __init__(self, configs):
        super().__init__()
        # multiscale
        patch_lens = [72, 36, 18, 9] #[360, 270, 180, 90, 60, 30, 15] #[72, 36, 18, 9]
        self.H = sum([int((configs.seq_len - patch_len) / configs.stride + 2) for patch_len in patch_lens])  
        # print("self.H",self.H)
        # original_patch
        # self.H = int((configs.seq_len - configs.patch_len) / configs.stride + 2)
        # dp
        # self.H = math.ceil(configs.seq_len / configs.patch_len)
        # self.H = int((configs.seq_len - configs.patch_len) / configs.stride + 1)
        self.W = configs.d_model
        # print("self.W",self.W)
        # 预先生成固定网格
        g0 = torch.linspace(-1, 1, self.H).unsqueeze(0).repeat(self.W, 1)  # [W, H]
        g1 = torch.linspace(-1, 1, self.W).unsqueeze(1).repeat(1, self.H)  # [W, H]
        grid = torch.stack([g0.T, g1.T], dim=-1)  # [H, W, 2]
        self.flow_proj = nn.Conv2d(configs.enc_in, 1, kernel_size=1)  # Project from nvars=127 to 2D flow
        self.register_buffer('grid', grid)  # [H, W, 2]

    def forward(self, x):
        # x: [B,C,H,W]
        # print("1",x.shape)
        x = self.flow_proj(x)
        x = x.transpose(1, 2).transpose(2, 3)  # [B,H,W,C]
        # print("2",x.shape)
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
    

# Modified DiffusionModule with KAN for adaptive, learnable diffusion
class DiffusionModule(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, grid_size=5, spline_order=3):
        super().__init__()
        self.input_dim = input_dim
        # Replace fixed Laplacian with learnable KANConv for physics-guided diffusion
        self.kan_diffuse = KANConv2d(input_dim, input_dim, kernel_size=3, grid_size=grid_size, spline_order=spline_order)
        # Initialize close to Laplacian for guidance
        laplacian = torch.tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32).view(1, 1, 3, 3).repeat(input_dim, 1, 1, 1) * 0.1
        self.kan_diffuse.conv.weight.data = laplacian  # Seed with Laplacian

    def forward(self, x):
        return x + self.kan_diffuse(x)  # Residual: u + learned diffusion term

# SST_Phy unchanged in structure, but now uses KAN-enhanced modules
class SST_Phy_kan(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.PhyCM = PhyCM(configs)  # Now KAN-based
        # self.PhyCM = FreqPhyCM(configs)
        self.wrap = BilinearWarpingScheme(configs)
        self.diffusion = DiffusionModule(input_dim=configs.enc_in)  # Now adaptive KAN
        self.downconv = nn.Sequential(
            nn.Conv2d(in_channels=configs.enc_in, out_channels=configs.enc_in, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(1, configs.enc_in),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        w = self.PhyCM(x)  # KAN-guided flow
        # print("w.shape",w.shape) # w.shape torch.Size([16, 127, 2, 16])
        im = self.wrap(x[:, -1].unsqueeze(1), w)
        output = self.downconv(self.diffusion(im))
        return output