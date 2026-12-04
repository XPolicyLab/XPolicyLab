"""Image preparation and state/action normalization."""
import cv2
import numpy as np
import torch
from PIL import Image


def encode_rgb(rgb):
    # Preserve RoboDojo's RGB-in / OpenCV-as-RGB-out convention.
    options = [cv2.IMWRITE_JPEG_QUALITY, 95,
               cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
    ok, data = cv2.imencode('.jpg', rgb, options)
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return data


def decode_jpeg(payload):
    return cv2.imdecode(np.frombuffer(bytes(payload), np.uint8), cv2.IMREAD_COLOR)


def online_rgb(rgb):
    return decode_jpeg(encode_rgb(rgb))


class Preprocessing:
    def normalize_state(self, value):
        x = torch.as_tensor(value, dtype=torch.float32)
        mean = torch.tensor(self.stats['state']['mean']).to(x.dtype)
        std = torch.tensor(self.stats['state']['std']).to(x.dtype)
        mask = std != 0
        normalized = torch.zeros_like(x)
        normalized[..., mask] = (x[..., mask] - mean[mask]) / std[mask]
        normalized[..., ~mask] = x[..., ~mask]
        return normalized.clamp(-5.0, 5.0).numpy()

    def denormalize_action(self, value):
        x = torch.as_tensor(value, dtype=torch.float32)
        mean = torch.tensor(self.stats['action']['mean']).to(x.dtype)
        std = torch.tensor(self.stats['action']['std']).to(x.dtype)
        return (x * std + mean).numpy()

    def example(self, images, instruction, history_state, history_mask):
        sizes = [self.contract['image_size_wh'], self.contract['current_head_size_wh'],
                 self.contract['image_size_wh'], self.contract['image_size_wh']]
        pictures = [Image.fromarray(online_rgb(np.asarray(image))).resize(tuple(size))
                    for image, size in zip(images, sizes)]
        return dict(image=pictures, lang=instruction,
                    history_state=self.normalize_state(history_state), history_mask=history_mask)
