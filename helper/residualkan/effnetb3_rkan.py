import torch
import torch.nn as nn


try:
    from .KANConv import KAN_Convolutional_Layer
except ImportError:
    from helper.residualkan.KANConv import KAN_Convolutional_Layer


class DepthwiseChebyshevKANConv(KAN_Convolutional_Layer):
    """
    Depthwise-like Chebyshev KAN convolution for the RKAN branch.

    KAN_Convolutional_Layer with n_convs=1 keeps the channel count unchanged.
    The surrounding 1x1 convolutions handle channel reduction and expansion.
    """

    def __init__(
        self,
        stride: int = 1,
        spline_order: int = 3,
        device: str = "cpu",
        use_layernorm: bool = False,
    ) -> None:
        super().__init__(
            n_convs=1,
            kernel_size=(3, 3),
            stride=(stride, stride),
            padding=(1, 1),
            dilation=(1, 1),
            grid_size=3,
            spline_order=spline_order,
            base_activation=nn.SiLU,
            skip_activation=True,
            weight_scaler=True,
            kan_type="chebyshev",
            normalization="tanh",
            use_linear=True,
            use_layernorm=use_layernorm,
            device=device,
        )

    def forward(self, x: torch.Tensor, update_grid: bool = False) -> torch.Tensor:
        # Keep the wrapped KAN modules aligned after model.to(device).
        current_device = str(x.device)
        self.device = current_device
        for conv in self.convs:
            conv.device = current_device

        return super().forward(x, update_grid=update_grid)


class RKAN_Block(nn.Module):
    """
    Residual KAN adapter around a main EfficientNet stage:

        y_out = F(x_in) + H(x_in)

    F is the original EfficientNet stage. H is a lightweight RKAN branch:
    1x1 reduce -> SiLU -> Chebyshev KAN -> BN -> 1x1 expand -> SiLU.
    The last RKAN block also applies one extra degree-2 Chebyshev KAN before
    the residual addition.
    """

    def __init__(
        self,
        stage: nn.Module,
        in_channels: int,
        out_channels: int,
        stride: int,
        reduce_ratio: int = 2,
        is_last_stage: bool = False,
        bn_eps: float = 1e-5,
        bn_momentum: float = 0.1,
        zero_init_residual: bool = True,
        device: str = "cpu",
    ) -> None:
        super().__init__()

        if reduce_ratio < 1:
            raise ValueError("reduce_ratio must be >= 1")

        hidden_channels = max(1, in_channels // reduce_ratio)

        self.stage = stage
        self.is_last_stage = is_last_stage

        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, stride=1, bias=False),
            nn.SiLU(inplace=True),
        )

        self.kan1 = DepthwiseChebyshevKANConv(
            stride=stride,
            spline_order=3,
            device=device,
        )
        self.bn1 = nn.BatchNorm2d(hidden_channels, eps=bn_eps, momentum=bn_momentum)

        self.expand = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.SiLU(inplace=True),
        )

        if is_last_stage:
            self.kan2 = DepthwiseChebyshevKANConv(
                stride=1,
                spline_order=2,
                device=device,
            )
            self.bn2 = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)
            self.out_bn = None
        else:
            self.kan2 = None
            self.bn2 = None
            self.out_bn = nn.BatchNorm2d(out_channels, eps=bn_eps, momentum=bn_momentum)

        self._init_rkan_branch(zero_init_residual=zero_init_residual)

    def _init_rkan_branch(self, zero_init_residual: bool) -> None:
        branch_modules = [self.reduce, self.kan1, self.bn1, self.expand]
        if self.kan2 is not None:
            branch_modules.extend([self.kan2, self.bn2])
        if self.out_bn is not None:
            branch_modules.append(self.out_bn)

        for module in branch_modules:
            for child in module.modules():
                self._init_branch_module(child)

        if zero_init_residual:
            final_bn = self.bn2 if self.is_last_stage else self.out_bn
            nn.init.zeros_(final_bn.weight)

    @staticmethod
    def _init_branch_module(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        main_out = self.stage(x)

        residual = self.reduce(x)
        residual = self.kan1(residual)
        residual = self.bn1(residual)
        residual = self.expand(residual)

        if self.is_last_stage:
            residual = self.kan2(residual)
            residual = self.bn2(residual)
        else:
            residual = self.out_bn(residual)

        if main_out.shape != residual.shape:
            raise RuntimeError(
                f"Shape mismatch when adding RKAN branch: main_out={main_out.shape}, "
                f"residual={residual.shape}. Check in/out channels and stride."
            )

        return main_out + residual
