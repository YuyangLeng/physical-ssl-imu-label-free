import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class IMUProjConfig:
    input_dim: int
    seq_len: int
    sensor_count: int = 6
    d_model: int = 128
    depth: int = 4
    nhead: int = 4
    decoder_depth: int = 2
    dropout: float = 0.0

    @property
    def channels_per_sensor(self) -> int:
        if self.input_dim % self.sensor_count != 0:
            raise ValueError(
                f"input_dim={self.input_dim} is not divisible by sensor_count={self.sensor_count}"
            )
        return self.input_dim // self.sensor_count


class IMUProjMAE(nn.Module):
    """Masked IMU projection encoder.

    This module follows the paper's Hybrid IMU Encoder idea for the
    noise-reduced IMUProj branch: mask in time and sensor dimensions, use
    temporal positional embeddings only, and expose a frozen encode() path for
    later physical SSL.
    """

    def __init__(self, config: IMUProjConfig):
        super().__init__()
        self.config = config
        channels = config.channels_per_sensor
        self.sensor_count = int(config.sensor_count)
        self.seq_len = int(config.seq_len)
        self.input_dim = int(config.input_dim)
        self.d_model = int(config.d_model)
        self.channels_per_sensor = int(channels)

        self.token_embed = nn.Linear(channels, config.d_model)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, config.d_model))
        self.time_embed = nn.Parameter(torch.zeros(1, config.seq_len, 1, config.d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.depth)
        self.encoder_norm = nn.LayerNorm(config.d_model)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=config.decoder_depth)
        self.decoder_norm = nn.LayerNorm(config.d_model)
        self.decoder_head = nn.Linear(config.d_model, channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.time_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def feature_to_sensor_tokens(self, x):
        if x.ndim != 3:
            raise ValueError(f"Expected [B,T,F] input, got {tuple(x.shape)}")
        if x.shape[1] != self.seq_len:
            raise ValueError(f"Expected seq_len={self.seq_len}, got {x.shape[1]}")
        if x.shape[2] != self.input_dim:
            raise ValueError(f"Expected input_dim={self.input_dim}, got {x.shape[2]}")
        return x.reshape(x.shape[0], x.shape[1], self.sensor_count, self.channels_per_sensor)

    def sensor_tokens_to_feature(self, x_sensor):
        return x_sensor.reshape(x_sensor.shape[0], x_sensor.shape[1], self.input_dim)

    def make_mask(self, batch_size, temporal_mask_ratio, sensor_mask_ratio, device):
        temporal_mask_ratio = float(temporal_mask_ratio)
        sensor_mask_ratio = float(sensor_mask_ratio)
        t_mask = torch.rand(batch_size, self.seq_len, 1, device=device) < temporal_mask_ratio
        s_mask = torch.rand(batch_size, 1, self.sensor_count, device=device) < sensor_mask_ratio
        mask = t_mask | s_mask
        # Keep every sample from degenerating to an unmasked MAE batch.
        no_mask = ~mask.reshape(batch_size, -1).any(dim=1)
        if bool(no_mask.any()):
            random_t = torch.randint(0, self.seq_len, (int(no_mask.sum()),), device=device)
            random_s = torch.randint(0, self.sensor_count, (int(no_mask.sum()),), device=device)
            mask[no_mask, random_t, random_s] = True
        return mask

    def encode_sensor_tokens(self, x_sensor, mask=None):
        h = self.token_embed(x_sensor)
        h = h + self.time_embed[:, : h.shape[1]]
        if mask is not None:
            h = torch.where(mask[..., None], self.mask_token.to(dtype=h.dtype), h)
        b, t, s, d = h.shape
        h = h.reshape(b, t * s, d)
        h = self.encoder(h)
        h = self.encoder_norm(h)
        return h.reshape(b, t, s, d)

    def encode(self, x, return_sensor_tokens=False):
        x_sensor = self.feature_to_sensor_tokens(x)
        z_sensor = self.encode_sensor_tokens(x_sensor, mask=None)
        if return_sensor_tokens:
            return z_sensor
        return z_sensor.mean(dim=2)

    def forward(self, x, temporal_mask_ratio=0.5, sensor_mask_ratio=0.25):
        x_sensor = self.feature_to_sensor_tokens(x)
        mask = self.make_mask(
            batch_size=x.shape[0],
            temporal_mask_ratio=temporal_mask_ratio,
            sensor_mask_ratio=sensor_mask_ratio,
            device=x.device,
        )
        z_sensor = self.encode_sensor_tokens(x_sensor, mask=mask)
        b, t, s, d = z_sensor.shape
        dec = self.decoder(z_sensor.reshape(b, t * s, d))
        dec = self.decoder_norm(dec).reshape(b, t, s, d)
        pred_sensor = self.decoder_head(dec)
        pred = self.sensor_tokens_to_feature(pred_sensor)
        return {
            "pred": pred,
            "pred_sensor": pred_sensor,
            "target_sensor": x_sensor,
            "mask": mask,
            "latent_time": z_sensor.mean(dim=2),
            "latent_sensor": z_sensor,
        }


def imu_proj_config_from_checkpoint(payload):
    if isinstance(payload, dict) and "config" in payload:
        return IMUProjConfig(**payload["config"])
    raise KeyError("Checkpoint does not contain an IMUProj config")


def load_imu_proj_checkpoint(path, map_location="cpu"):
    payload = torch.load(path, map_location=map_location)
    config = imu_proj_config_from_checkpoint(payload)
    model = IMUProjMAE(config)
    model.load_state_dict(payload["model"])
    return model, payload


def freeze_module(module):
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)
    return module


def latent_smooth_l1(z_hat, z_target):
    return torch.nn.functional.smooth_l1_loss(z_hat, z_target)
