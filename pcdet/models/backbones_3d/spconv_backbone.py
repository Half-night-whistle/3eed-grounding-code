import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from functools import partial
# from .spconv_backbone import VoxelBackBone8x



# from functools import partial

# import torch.nn as nn

from ...utils.spconv_utils import replace_feature, spconv


def post_act_block(in_channels, out_channels, kernel_size, indice_key=None, stride=1, padding=0,
                   conv_type='subm', norm_fn=None):

    if conv_type == 'subm':
        conv = spconv.SubMConv3d(in_channels, out_channels, kernel_size, bias=False, indice_key=indice_key)
    elif conv_type == 'spconv':
        conv = spconv.SparseConv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                                   bias=False, indice_key=indice_key)
    elif conv_type == 'inverseconv':
        conv = spconv.SparseInverseConv3d(in_channels, out_channels, kernel_size, indice_key=indice_key, bias=False)
    else:
        raise NotImplementedError

    m = spconv.SparseSequential(
        conv,
        norm_fn(out_channels),
        nn.ReLU(),
    )

    return m


class SparseBasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, norm_fn=None, downsample=None, indice_key=None):
        super(SparseBasicBlock, self).__init__()

        assert norm_fn is not None
        bias = norm_fn is not None
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn1 = norm_fn(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=bias, indice_key=indice_key
        )
        self.bn2 = norm_fn(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = replace_feature(out, self.bn1(out.features))
        out = replace_feature(out, self.relu(out.features))

        out = self.conv2(out)
        out = replace_feature(out, self.bn2(out.features))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = replace_feature(out, out.features + identity.features)
        out = replace_feature(out, self.relu(out.features))

        return out


class VoxelBackBone8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, 16, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(16),
            nn.ReLU(),
        )
        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            block(16, 16, 3, norm_fn=norm_fn, padding=1, indice_key='subm1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408, 41] <- [800, 704, 21]
            block(16, 32, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            block(32, 32, 3, norm_fn=norm_fn, padding=1, indice_key='subm2'),
            block(32, 32, 3, norm_fn=norm_fn, padding=1, indice_key='subm2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704, 21] <- [400, 352, 11]
            block(32, 64, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm3'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352, 11] <- [200, 176, 5]
            block(64, 64, 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm4'),
            block(64, 64, 3, norm_fn=norm_fn, padding=1, indice_key='subm4'),
        )

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(64, 128, (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(128),
            nn.ReLU(),
        )
        self.num_point_features = 128
        self.backbone_channels = {
            'x_conv1': 16,
            'x_conv2': 32,
            'x_conv3': 64,
            'x_conv4': 64
        }



    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )

        x = self.conv_input(input_sp_tensor)

        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)

        # for detection head
        # [200, 176, 5] -> [200, 176, 2]
        out = self.conv_out(x_conv4)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })
        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })

        return batch_dict


class VoxelResBackBone8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, 16, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(16),
            nn.ReLU(),
        )
        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            SparseBasicBlock(16, 16, norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(16, 16, norm_fn=norm_fn, indice_key='res1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408, 41] <- [800, 704, 21]
            block(16, 32, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            SparseBasicBlock(32, 32, norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(32, 32, norm_fn=norm_fn, indice_key='res2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704, 21] <- [400, 352, 11]
            block(32, 64, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            SparseBasicBlock(64, 64, norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(64, 64, norm_fn=norm_fn, indice_key='res3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352, 11] <- [200, 176, 5]
            block(64, 128, 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
            SparseBasicBlock(128, 128, norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(128, 128, norm_fn=norm_fn, indice_key='res4'),
        )

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(128, 128, (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(128),
            nn.ReLU(),
        )
        self.num_point_features = 128
        self.backbone_channels = {
            'x_conv1': 16,
            'x_conv2': 32,
            'x_conv3': 64,
            'x_conv4': 128
        }

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        x = self.conv_input(input_sp_tensor)

        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)

        # for detection head
        # [200, 176, 5] -> [200, 176, 2]
        out = self.conv_out(x_conv4)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })

        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })
        
        return batch_dict


# ------------------------------------------------------- # 
# ------------------New 3D Backbone---------------------- #
# ------------------------------------------------------- # 
class VoxelWideResBackBone8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.input_channels = model_cfg.IN_CHANNELS
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        self.wide_factor = model_cfg.WIDE_FACTOR
        
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(self.input_channels, 16*self.wide_factor, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(16*self.wide_factor),
            nn.ReLU(),
        )
        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            SparseBasicBlock(16*self.wide_factor, 16*self.wide_factor, norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(16*self.wide_factor, 16*self.wide_factor, norm_fn=norm_fn, indice_key='res1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408, 41] <- [800, 704, 21]
            block(16*self.wide_factor, 32*self.wide_factor, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            SparseBasicBlock(32*self.wide_factor, 32*self.wide_factor, norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(32*self.wide_factor, 32*self.wide_factor, norm_fn=norm_fn, indice_key='res2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704, 21] <- [400, 352, 11]
            block(32*self.wide_factor, 64*self.wide_factor, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            SparseBasicBlock(64*self.wide_factor, 64*self.wide_factor, norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(64*self.wide_factor, 64*self.wide_factor, norm_fn=norm_fn, indice_key='res3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352, 11] <- [200, 176, 5]
            block(64*self.wide_factor, 128*self.wide_factor, 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
            SparseBasicBlock(128*self.wide_factor, 128*self.wide_factor, norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(128*self.wide_factor, 128*self.wide_factor, norm_fn=norm_fn, indice_key='res4'),
        )

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(128*self.wide_factor, 128*self.wide_factor, (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(128*self.wide_factor),
            nn.ReLU(),
        )
        self.num_point_features = 128
        self.backbone_channels = {
            'x_conv1': 16*self.wide_factor,
            'x_conv2': 32*self.wide_factor,
            'x_conv3': 64*self.wide_factor,
            'x_conv4': 128*self.wide_factor
        }

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features_after_scn'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        x = self.conv_input(input_sp_tensor)

        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)

        # for detection head
        # [200, 176, 5] -> [200, 176, 2]
        out = self.conv_out(x_conv4)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })

        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })
        
        return batch_dict


class VoxelWideResBackBone_L8x(nn.Module):
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.sparse_shape = grid_size[::-1] + [1, 0, 0]

        self.wide_factor = model_cfg.WIDE_FACTOR
        
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, 16*self.wide_factor, 3, padding=1, bias=False, indice_key='subm1'),
            norm_fn(16*self.wide_factor),
            nn.ReLU(),
        )
        block = post_act_block

        self.conv1 = spconv.SparseSequential(
            SparseBasicBlock(16*self.wide_factor, 16*self.wide_factor, norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(16*self.wide_factor, 16*self.wide_factor, norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(16*self.wide_factor, 16*self.wide_factor, norm_fn=norm_fn, indice_key='res1'),
            SparseBasicBlock(16*self.wide_factor, 16*self.wide_factor, norm_fn=norm_fn, indice_key='res1'),
        )

        self.conv2 = spconv.SparseSequential(
            # [1600, 1408, 41] <- [800, 704, 21]
            block(16*self.wide_factor, 32*self.wide_factor, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv2', conv_type='spconv'),
            SparseBasicBlock(32*self.wide_factor, 32*self.wide_factor, norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(32*self.wide_factor, 32*self.wide_factor, norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(32*self.wide_factor, 32*self.wide_factor, norm_fn=norm_fn, indice_key='res2'),
            SparseBasicBlock(32*self.wide_factor, 32*self.wide_factor, norm_fn=norm_fn, indice_key='res2'),
        )

        self.conv3 = spconv.SparseSequential(
            # [800, 704, 21] <- [400, 352, 11]
            block(32*self.wide_factor, 64*self.wide_factor, 3, norm_fn=norm_fn, stride=2, padding=1, indice_key='spconv3', conv_type='spconv'),
            SparseBasicBlock(64*self.wide_factor, 64*self.wide_factor, norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(64*self.wide_factor, 64*self.wide_factor, norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(64*self.wide_factor, 64*self.wide_factor, norm_fn=norm_fn, indice_key='res3'),
            SparseBasicBlock(64*self.wide_factor, 64*self.wide_factor, norm_fn=norm_fn, indice_key='res3'),
        )

        self.conv4 = spconv.SparseSequential(
            # [400, 352, 11] <- [200, 176, 5]
            block(64*self.wide_factor, 128*self.wide_factor, 3, norm_fn=norm_fn, stride=2, padding=(0, 1, 1), indice_key='spconv4', conv_type='spconv'),
            SparseBasicBlock(128*self.wide_factor, 128*self.wide_factor, norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(128*self.wide_factor, 128*self.wide_factor, norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(128*self.wide_factor, 128*self.wide_factor, norm_fn=norm_fn, indice_key='res4'),
            SparseBasicBlock(128*self.wide_factor, 128*self.wide_factor, norm_fn=norm_fn, indice_key='res4'),
        )

        last_pad = 0
        last_pad = self.model_cfg.get('last_pad', last_pad)
        self.conv_out = spconv.SparseSequential(
            # [200, 150, 5] -> [200, 150, 2]
            spconv.SparseConv3d(128*self.wide_factor, 128*self.wide_factor, (3, 1, 1), stride=(2, 1, 1), padding=last_pad,
                                bias=False, indice_key='spconv_down2'),
            norm_fn(128*self.wide_factor),
            nn.ReLU(),
        )
        self.num_point_features = 128
        self.backbone_channels = {
            'x_conv1': 16*self.wide_factor,
            'x_conv2': 32*self.wide_factor,
            'x_conv3': 64*self.wide_factor,
            'x_conv4': 128*self.wide_factor
        }

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size: int
                vfe_features: (num_voxels, C)
                voxel_coords: (num_voxels, 4), [batch_idx, z_idx, y_idx, x_idx]
        Returns:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        """
        voxel_features, voxel_coords = batch_dict['voxel_features'], batch_dict['voxel_coords']
        batch_size = batch_dict['batch_size']
        input_sp_tensor = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=self.sparse_shape,
            batch_size=batch_size
        )
        x = self.conv_input(input_sp_tensor)

        x_conv1 = self.conv1(x)
        x_conv2 = self.conv2(x_conv1)
        x_conv3 = self.conv3(x_conv2)
        x_conv4 = self.conv4(x_conv3)

        # for detection head
        # [200, 176, 5] -> [200, 176, 2]
        out = self.conv_out(x_conv4)

        batch_dict.update({
            'encoded_spconv_tensor': out,
            'encoded_spconv_tensor_stride': 8
        })
        batch_dict.update({
            'multi_scale_3d_features': {
                'x_conv1': x_conv1,
                'x_conv2': x_conv2,
                'x_conv3': x_conv3,
                'x_conv4': x_conv4,
            }
        })

        batch_dict.update({
            'multi_scale_3d_strides': {
                'x_conv1': 1,
                'x_conv2': 2,
                'x_conv3': 4,
                'x_conv4': 8,
            }
        })
        
        return batch_dict
class VoxelBackBone8xContextFusion(VoxelBackBone8x):
    """
    Voxel Backbone with Multi-modal Context Fusion (Qwen3-VL Features).
    Input: Sparse Voxel Tensor (Stride 1 -> 8)
    Fusion: Happens at the final stage (Stride 8)
    """
    def __init__(self, model_cfg, input_channels, grid_size, **kwargs):
        super().__init__(model_cfg, input_channels, grid_size, **kwargs)
        
        # --- [1] 硬编码区域 (待检测) ---
        # 你的 Waymo 配置通常是:
        # VOXEL_SIZE: [0.1, 0.1, 0.15]
        # POINT_CLOUD_RANGE: [-75.2, -75.2, -2, 75.2, 75.2, 4]
        self.voxel_size_val = [0.1, 0.1, 0.15]
        self.pc_range_val = [-75.2, -75.2, -2, 75.2, 75.2, 4]
        
        # --- [2] 自动校验逻辑 ---
        # 计算理论上的 grid_size = (max - min) / voxel_size
        pc_range = np.array(self.pc_range_val)
        voxel_size = np.array(self.voxel_size_val)
        
        # grid_size 通常是 [X, Y, Z] 格式
        calculated_grid_size = np.round((pc_range[3:6] - pc_range[0:3]) / voxel_size).astype(np.int64)
        
        # 传入的 grid_size 也是 numpy array
        input_grid_size = np.array(grid_size)

        print(f"\n{'='*20} 3EED Backbone Config Check {'='*20}")
        print(f"[Check] Hardcoded Voxel Size: {self.voxel_size_val}")
        print(f"[Check] Hardcoded Range:      {self.pc_range_val}")
        print(f"[Check] Calculated Grid Size: {calculated_grid_size}")
        print(f"[Check] Actual Input Grid:    {input_grid_size}")

        # 允许微小误差 (floating point error)
        if not np.allclose(calculated_grid_size, input_grid_size, atol=1):
            error_msg = (
                f"\n\n[CRITICAL ERROR] 硬编码参数与 yaml 配置文件不匹配！\n"
                f"Backbone 中的硬编码导致 grid_size={calculated_grid_size}\n"
                f"但 yaml 配置产生的 grid_size={input_grid_size}\n"
                f"请修改 spconv_backbone.py 中的 self.voxel_size_val 和 self.pc_range_val\n"
            )
            raise ValueError(error_msg)
        else:
            print("[Check] ✅ Configuration Match! Hardcoded values are correct.")
        print(f"{'='*60}\n")

        # --- [3] 模型层定义 (保持不变) ---
        self.img_dim = 4096       
        self.fusion_dim = 128     
        
        self.img_projector = nn.Sequential(
            nn.Linear(self.img_dim, self.fusion_dim),
            nn.BatchNorm1d(self.fusion_dim),
            nn.ReLU()
        )
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(128 + self.fusion_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

    def get_lifted_features(self, sparse_tensor, batch_dict):
        """
        核心函数: 3D Voxel -> 2D Image 投影与特征采样
        """
        # 1. 获取体素中心的物理坐标 (LiDAR 系)
        indices = sparse_tensor.indices # (N_vox, 4) -> [batch_idx, z, y, x]
        
        # 从配置中获取体素大小和点云范围
        # voxel_size = torch.tensor(self.model_cfg.VOXEL_SIZE, device=indices.device)
        # pc_range = torch.tensor(self.model_cfg.POINT_CLOUD_RANGE, device=indices.device)
        # VOXEL_SIZE: [0.1, 0.1, 0.15]
        # voxel_size = torch.tensor([0.1, 0.1, 0.15], device=indices.device)
        # POINT_CLOUD_RANGE: [-75.2, -75.2, -2, 75.2, 75.2, 4]
        # pc_range = torch.tensor([-75.2, -75.2, -2, 75.2, 75.2, 4], device=indices.device)
        
        voxel_size = torch.tensor(self.voxel_size_val, device=indices.device).float()
        pc_range = torch.tensor(self.pc_range_val, device=indices.device).float()
        
        # 计算公式: Center = (Index + 0.5) * Voxel_Size * Stride + Origin
        # 注意: encoded_spconv_tensor 是 8x 下采样后的结果
        spatial_indices = indices[:, 1:][:, [2, 1, 0]].float() # [z,y,x] -> [x,y,z]
        voxel_centers = (spatial_indices + 0.5) * voxel_size * 8 + pc_range[:3]
        
        # 2. 准备特征数据 (从 Dataset 加载的 List)
        # 必须检查是否加载了特征，否则无法融合
        ctx_features_list = batch_dict.get('ctx_features', None)
        grid_thw_list = batch_dict.get('grid_thw', None)
        
        if ctx_features_list is None or grid_thw_list is None:
            return None

        batch_size = batch_dict['batch_size']
        sampled_feats_list = []
        
        for b in range(batch_size):
            # 获取当前 Batch 的体素掩码
            mask = (indices[:, 0] == b)
            if not mask.any(): 
                continue
            
            # (N_active, 3)
            points_3d = voxel_centers[mask] 
            
            # --- 坐标转换 (LiDAR -> Camera -> Image) ---
            # 必须确保 V2C 和 P2 与当前点云坐标系一致 (即 Source View)
            V2C = batch_dict['trans_lidar_to_cam'][b] # (4, 4)
            P2 = batch_dict['trans_cam_to_img'][b]    # (3, 3) or (3, 4)
            
            # Step A: LiDAR -> Camera
            points_hom = torch.cat([points_3d, torch.ones_like(points_3d[:, :1])], dim=1) # (N, 4)
            points_cam = torch.matmul(points_hom, V2C.T) # (N, 4)
            
            # Step B: Camera -> Image Pixel (UV)
            # 处理 3x3 内参 (Waymo JSON 格式)
            if P2.shape == (3, 3):
                points_cam_xyz = points_cam[:, :3]
                points_img = torch.matmul(points_cam_xyz, P2.T) # (N, 3) -> (u*z, v*z, z)
            else:
                # 处理 3x4 投影矩阵 (KITTI 格式)
                points_img = torch.matmul(points_cam, P2.T)

            # Step C: 透视除法与有效性过滤
            depth = points_img[:, 2:3]
            # 过滤相机后方点 (z < epsilon)
            valid_mask = (depth > 1e-3).squeeze()
            
            # 初始化 UV 坐标
            uv = torch.zeros_like(points_img[:, :2])
            if valid_mask.any():
                uv[valid_mask] = points_img[valid_mask, :2] / depth[valid_mask]
            
            # --- 采样网格构建 (Grid Sample) ---
            # 获取原始图像尺寸用于归一化
            img_shape = batch_dict['image_shape'][b] # [H, W]
            H_raw, W_raw = img_shape[0], img_shape[1]
            
            # 归一化到 [-1, 1]
            uv_norm = torch.zeros_like(uv)
            uv_norm[:, 0] = (uv[:, 0] / W_raw) * 2 - 1 # u
            uv_norm[:, 1] = (uv[:, 1] / H_raw) * 2 - 1 # v
            
            # --- 2D 特征图重构 ---
            # 加载特征 (N_tokens, C)
            feat_flat = torch.as_tensor(ctx_features_list[b], device=indices.device, dtype=torch.float32)
            # 加载 Grid 信息 [1, H_f, W_f]
            grid_info = grid_thw_list[b].flatten() 
            H_f, W_f = int(grid_info[1]), int(grid_info[2])
            
            # 尺寸对齐 (处理 Padding/Truncation)
            expected_tokens = H_f * W_f
            if feat_flat.shape[0] > expected_tokens:
                feat_flat = feat_flat[:expected_tokens]
            elif feat_flat.shape[0] < expected_tokens:
                pad_len = expected_tokens - feat_flat.shape[0]
                feat_flat = F.pad(feat_flat, (0, 0, 0, pad_len))
                
            # Reshape: (N, C) -> (1, C, H, W)
            feat_map = feat_flat.view(1, H_f, W_f, self.img_dim).permute(0, 3, 1, 2)
            
            # --- 双线性采样 ---
            # grid shape: (1, 1, N_vox, 2)
            grid = uv_norm.unsqueeze(0).unsqueeze(0)
            
            # Sampled shape: (1, C, 1, N_vox)
            sampled = F.grid_sample(feat_map, grid, align_corners=False, padding_mode='zeros')
            
            # (1, C, 1, N_vox) -> (N_vox, C)
            sampled = sampled.squeeze().permute(1, 0)
            
            # 将无效点特征置零
            if not valid_mask.all():
                sampled[~valid_mask] = 0.0
                
            sampled_feats_list.append(sampled)
            
        if len(sampled_feats_list) > 0:
            return torch.cat(sampled_feats_list, dim=0)
        else:
            return torch.zeros((indices.shape[0], self.img_dim), device=indices.device)

    def forward(self, batch_dict):
        # 1. 执行原有的稀疏卷积逻辑
        batch_dict = super().forward(batch_dict)
        
        sp_tensor = batch_dict['encoded_spconv_tensor']
        geo_features = sp_tensor.features # (N_vox, 128)
        
        # 2. 执行特征融合逻辑
        if 'ctx_features' in batch_dict:
            # A. Lifting (获取对应 2D 特征)
            img_feats = self.get_lifted_features(sp_tensor, batch_dict) # (N_vox, 4096)
            
            if img_feats is not None:
                # B. 降维 (4096 -> 128)
                img_feats_proj = self.img_projector(img_feats)
                
                # C. 拼接 (128 + 128 = 256)
                cat_feats = torch.cat([geo_features, img_feats_proj], dim=1)
                
                # D. 融合 (256 -> 128)
                fused_feats = self.fusion_layer(cat_feats)
                
                # E. 更新稀疏张量特征
                sp_tensor = sp_tensor.replace_feature(fused_feats)
                batch_dict['encoded_spconv_tensor'] = sp_tensor
        
        return batch_dict
