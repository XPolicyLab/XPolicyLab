# coding=utf-8
# Copyright (C) 2026 Tencent.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Three-view history batches for official-data supervised training."""
import random
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .image_corrupt import image_corrupt
from .lerobot_dataset import RoboDojoLeRobotVLADataset


def configure_era0_dataloader_worker(worker_id):
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)


class VLADataset(Dataset):
    def __init__(self, config):
        if config.dataset.source != 'robodojo_lerobot':
            raise ValueError('Only the official LeRobot v3 export is supported')
        if config.dataset.camera_randomcrop_aug:
            raise ValueError('Random crop is disabled for this recipe')
        self.hdf5_dataset = RoboDojoLeRobotVLADataset(config)
        self.image_size = config.dataset.image_size
        self.auto_adjust_image_brightness = config.dataset.auto_adjust_image_brightness
        self.image_aug = config.dataset.image_aug

    def _preprocess_image(self, image):
        image = Image.fromarray(image)
        image = transforms.Resize(self.image_size)(image)
        if self.auto_adjust_image_brightness:
            brightness = float(np.asarray(image, dtype=np.float32).mean()) / 255.0
            if brightness <= .15:
                image = transforms.ColorJitter(brightness=(1.75, 1.75))(image)
        if self.image_aug and random.random() > .5:
            kind = random.choice(['corrput_only', 'color_only', 'both'])
            if kind != 'corrput_only':
                image = transforms.ColorJitter(brightness=.3, contrast=.4, saturation=.5, hue=.05)(image)
            if kind != 'color_only':
                image = image_corrupt(image)
        return torch.from_numpy(np.array(image)).permute(2, 0, 1)

    def __len__(self):
        return len(self.hdf5_dataset)

    def __getitem__(self, index):
        try:
            sample = self.hdf5_dataset.get_item(index)
            history = self.hdf5_dataset.IMG_HISTORY_SIZE_PER_VIEW
            size = self.hdf5_dataset.IMG_HISORY_SIZE
            views, masks = [], []
            for camera, count in zip(('cam_high', 'cam_left_wrist', 'cam_right_wrist'), history):
                images, valid = sample[camera], sample[camera + '_mask']
                tensors = [None] * size
                zero = None
                for slot in range(size - count, size):
                    if valid[slot]:
                        tensors[slot] = self._preprocess_image(images[slot])
                        if zero is None:
                            zero = torch.zeros_like(tensors[slot])
                if zero is None:
                    shape = transforms.Resize(self.image_size)(Image.fromarray(images[-1])).size
                    zero = torch.zeros((3, shape[1], shape[0]), dtype=torch.uint8)
                views.append(torch.stack([x if x is not None else zero for x in tensors]))
                masks.append(valid)
            return dict(states=torch.from_numpy(sample['state']).float(),
                        actions=torch.from_numpy(sample['actions']).float(),
                        images_history=views, images_history_mask=torch.from_numpy(np.stack(masks)),
                        image_hist_size=torch.tensor(history, dtype=torch.int32),
                        instructions=sample['meta']['instruction'])
        except (KeyboardInterrupt, SystemExit, MemoryError):
            raise
        except Exception as error:
            raise RuntimeError(f'Invalid training sample index={index}') from error


class VLADataCollator:
    def __call__(self, instances: Sequence[dict]):
        batch = {f'observation.images.{name}': torch.stack(
            [sample['images_history'][view] for sample in instances]) / 255.0
            for view, name in enumerate(('top_head', 'hand_left', 'hand_right'))}
        batch.update({
            'observation.state': torch.stack([x['states'][0] for x in instances]),
            'action': torch.stack([x['actions'] for x in instances]),
            'task': [x['instructions'] for x in instances],
            'observation.images.history_mask': torch.stack([x['images_history_mask'] for x in instances]),
            'observation.images.history_size': torch.stack([x['image_hist_size'] for x in instances]),
        })
        return batch
