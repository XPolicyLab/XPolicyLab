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

'Image-corruption augmentation for Era0 training.'

import numpy as np
from PIL import Image

_MAX_NOISE = 0.05 * 255.0

def _noise_shape(image_arr: np.ndarray) -> tuple[int, ...]:
    if image_arr.ndim == 3 and np.random.random() < 0.5:
        return image_arr.shape
    if image_arr.ndim == 3:
        return image_arr.shape[:2] + (1,)
    return image_arr.shape

def image_corrupt(image: Image.Image) -> Image.Image:
    image_arr = np.asarray(image)
    dtype = image_arr.dtype
    work_arr = image_arr.astype(np.float32, copy=False)

    scale = np.random.uniform(0.0, _MAX_NOISE)
    noise_kind = np.random.choice(["gaussian", "laplace", "poisson"])
    shape = _noise_shape(image_arr)
    if noise_kind == "gaussian":
        noise = np.random.normal(loc=0.0, scale=scale, size=shape)
    elif noise_kind == "laplace":
        noise = np.random.laplace(loc=0.0, scale=scale, size=shape)
    else:
        noise = np.random.poisson(lam=scale, size=shape)

    corrupted = np.clip(work_arr + noise, 0, 255)
    return Image.fromarray(corrupted.astype(dtype, copy=False), mode=image.mode)
