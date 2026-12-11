from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    bands: int
    classes: int
    hidden_dim: int
    train_per_class: int
    gate_floor: float
    recovery_kernel: int
    recovery_alpha: float
    use_gt_evidence: bool
    shape: tuple
    split_dir: str
    image_file: str
    label_file: str
    image_keys: tuple
    label_keys: tuple
    epochs: int


DATASETS = {
    "UP": DatasetConfig(
        "UP", 103, 9, 128, 15, 0.5, 9, 1.0, True,
        (610, 340), "PaviaU_15", "PaviaU.mat", "PaviaU_gt.mat",
        ("paviaU",), ("paviaU_gt",),
        epochs=300,
    ),
    "Houston": DatasetConfig(
        "Houston", 144, 15, 128, 15, 0.3, 11, 0.85, True,
        (349, 1905), "Houston_15", "Houston.mat", "Houston_GT.mat",
        ("Houston", "houston", "GRSS2013"),
        ("Houston_GT", "houston_gt", "GRSS2013_gt"),
        epochs=300,
    ),
    "HanChuan": DatasetConfig(
        "HanChuan", 274, 16, 256, 30, 0.5, 13, 1.0, False,
        (1217, 303), "Whuhi_hanchuan_30", "WHU_Hi_HanChuan.mat",
        "WHU_Hi_HanChuan_gt.mat", ("WHU_Hi_HanChuan",),
        ("WHU_Hi_HanChuan_gt",),
        epochs=300,
    ),
}


def _read_mat(path, keys):
    if not path.is_file():
        raise FileNotFoundError("Required dataset file is missing: {}".format(path))
    values = sio.loadmat(path)
    for key in keys:
        if key in values:
            return values[key]
    raise KeyError("{} must contain one of {}".format(path, keys))


def stretch_image(image):
    bands = []
    for channel in range(image.shape[2]):
        band = image[:, :, channel]
        low = np.percentile(band, 2)
        high = np.percentile(band, 98)
        scale = high - low
        if scale <= np.finfo(np.float32).eps:
            band = (band > high).astype(np.float32)
        else:
            band = (band - low) / scale
        bands.append(band)
    image = np.clip(np.stack(bands, axis=-1), 0, 1)
    return (image * 255).astype(np.uint8)


def load_scene(dataset, data_root, device):
    config = DATASETS[dataset]
    directory = Path(data_root) / dataset
    image = _read_mat(directory / config.image_file, config.image_keys)
    labels = _read_mat(directory / config.label_file, config.label_keys)
    expected = config.shape + (config.bands,)
    if image.shape != expected or labels.shape != config.shape:
        raise ValueError(
            "{} expects image {} and labels {}; received {} and {}".format(
                dataset, expected, config.shape, image.shape, labels.shape
            )
        )
    if not np.all(np.isfinite(labels)) or not np.array_equal(labels, labels.astype(np.int64)):
        raise ValueError("Ground-truth labels must be finite integers")
    labels = labels.astype(np.int64, copy=False)
    if not np.array_equal(np.unique(labels), np.arange(config.classes + 1)):
        raise ValueError("{} labels must contain background 0 and classes 1--{}".format(dataset, config.classes))
    image = stretch_image(image)
    image = torch.from_numpy(image.transpose(2, 0, 1)).contiguous()
    image = image.to(dtype=torch.float32).div(255.0).unsqueeze(0).to(device)
    return image, labels


def load_split(dataset, labels, split_root=None):
    config = DATASETS[dataset]
    flat = labels.reshape(-1)
    if split_root is None:
        train, test = [], []
        for cls in range(1, config.classes + 1):
            indices = np.flatnonzero(flat == cls)
            np.random.RandomState(12345).shuffle(indices)
            train.append(indices[:config.train_per_class])
            test.append(indices[config.train_per_class:])
        train = np.concatenate(train).astype(np.int64, copy=False)
        test = np.concatenate(test).astype(np.int64, copy=False)
    else:
        directory = Path(split_root) / config.split_dir
        train = np.load(directory / "train_array.npy", allow_pickle=False)
        test = np.load(directory / "test_array.npy", allow_pickle=False)
        for indices in (train, test):
            if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
                raise ValueError("Split indices must be one-dimensional integer arrays")
        train = train.astype(np.int64, copy=False)
        test = test.astype(np.int64, copy=False)
    combined = np.concatenate((train, test))
    valid = np.flatnonzero(flat > 0)
    if combined.size != valid.size or not np.array_equal(np.sort(combined), valid):
        raise ValueError("Train and test indices must partition all labeled pixels exactly once")
    counts = np.bincount(flat[train], minlength=config.classes + 1)[1:]
    if not np.array_equal(counts, np.full(config.classes, config.train_per_class)):
        raise ValueError("{} requires {} training pixels per class".format(dataset, config.train_per_class))
    return train, test


def label_map(labels, indices, device):
    target = np.full(labels.size, -1, dtype=np.int64)
    target[indices] = labels.reshape(-1)[indices] - 1
    return torch.from_numpy(target.reshape(labels.shape)).to(device)
