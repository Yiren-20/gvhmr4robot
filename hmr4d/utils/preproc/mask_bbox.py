from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from hmr4d.utils.net_utils import moving_average_smooth
from hmr4d.utils.seq_utils import get_frame_id_list_from_mask, linear_interpolate_frame_ids
from hmr4d.utils.video_io_utils import get_video_reader, get_video_lwh


def _frame_to_mask(frame, mask_thr=10):
    if frame.ndim == 2:
        return frame > mask_thr
    return np.any(frame > mask_thr, axis=-1)


def _mask_to_xyxy(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [xs.min(), ys.min(), xs.max(), ys.max()]


def get_bbx_xyxy_from_mask_video(mask_video_path, mask_thr=10, min_area=64, smooth_window=5):
    mask_video_path = Path(mask_video_path)
    assert mask_video_path.exists(), f"Mask video not found at {mask_video_path}"

    length = get_video_lwh(mask_video_path)[0]
    bbx_xyxy = torch.zeros((length, 4), dtype=torch.float32)
    valid_mask = torch.zeros(length, dtype=torch.bool)

    reader = get_video_reader(mask_video_path)
    for frame_id, frame in tqdm(enumerate(reader), total=length, desc="Mask Tracking"):
        mask = _frame_to_mask(frame, mask_thr=mask_thr)
        if mask.sum() < min_area:
            continue

        xyxy = _mask_to_xyxy(mask)
        if xyxy is None:
            continue

        bbx_xyxy[frame_id] = torch.tensor(xyxy, dtype=torch.float32)
        valid_mask[frame_id] = True
    reader.close()

    if not valid_mask.any():
        raise RuntimeError(
            f"No valid foreground pixels were found in mask video {mask_video_path}. "
            "Please check the mask or lower --mask_thr/--mask_min_area."
        )

    bbx_xyxy = linear_interpolate_frame_ids(bbx_xyxy, get_frame_id_list_from_mask(~valid_mask))
    if smooth_window > 1:
        bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=smooth_window, dim=0)
        bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=smooth_window, dim=0)

    return bbx_xyxy
