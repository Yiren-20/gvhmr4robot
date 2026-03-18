from pathlib import Path

import numpy as np
import torch

from hmr4d.utils.geo.hmr_cam import bbx_xyxy_from_masked_x
from hmr4d.utils.net_utils import moving_average_smooth
from hmr4d.utils.seq_utils import get_frame_id_list_from_mask, linear_interpolate_frame_ids


def load_kp2d(kp2d_path):
    kp2d_path = Path(kp2d_path)
    assert kp2d_path.exists(), f"Keypoint file not found at {kp2d_path}"

    if kp2d_path.suffix == ".npy":
        kp2d = torch.from_numpy(np.load(kp2d_path)).float()
    elif kp2d_path.suffix in {".pt", ".pth"}:
        kp2d = torch.load(kp2d_path)
        if isinstance(kp2d, dict):
            for key in ["kp2d", "keypoints", "joints2d"]:
                if key in kp2d:
                    kp2d = kp2d[key]
                    break
        if not isinstance(kp2d, torch.Tensor):
            kp2d = torch.tensor(kp2d).float()
    else:
        raise ValueError(f"Unsupported keypoint file format: {kp2d_path.suffix}")

    assert kp2d.ndim == 3, f"Expected kp2d shape (L, J, 3), got {tuple(kp2d.shape)}"
    assert kp2d.shape[-1] == 3, f"Expected last dim to be 3, got {kp2d.shape[-1]}"
    assert kp2d.shape[1] == 17, f"Expected 17 joints, got {kp2d.shape[1]}"
    return kp2d.float()


def get_bbx_xyxy_from_kp2d(kp2d, conf_thr=0.1, min_valid_joints=3, smooth_window=5):
    assert isinstance(kp2d, torch.Tensor)
    assert kp2d.ndim == 3 and kp2d.shape[-1] == 3

    visible_mask = kp2d[..., 2] > conf_thr
    valid_mask = visible_mask.sum(dim=-1) >= min_valid_joints
    if not valid_mask.any():
        raise RuntimeError(
            "No valid frames found in external keypoints. "
            "Please check the keypoint order/confidence or lower --kp2d_conf_thr."
        )

    bbx_xyxy = torch.zeros((kp2d.shape[0], 4), dtype=torch.float32)
    bbx_xyxy[valid_mask] = bbx_xyxy_from_masked_x(kp2d[valid_mask, :, :2], visible_mask[valid_mask]).float()

    bbx_xyxy = linear_interpolate_frame_ids(bbx_xyxy, get_frame_id_list_from_mask(~valid_mask))
    if smooth_window > 1:
        bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=smooth_window, dim=0)
        bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=smooth_window, dim=0)
    return bbx_xyxy
