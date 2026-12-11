# PNEC-Mamba

weights: https://pan.baidu.com/s/1kl6XIidilM8WCNE2zfmbVg?pwd=zge2 提取码: zge2 

data: https://pan.baidu.com/s/1quNA7KEM6GR4QeuJAW_Ibg?pwd=2tsa 提取码: 2tsa 


Code for **PNEC-Mamba: Prototype-Guided Positive-Negative Evidence Calibration for Hyperspectral Image Classification**.

This repository supports training and evaluation on University of Pavia (UP), Houston 2013, and WHU-Hi-HanChuan. It contains one entry point and three implementation modules. Datasets, trained weights, binary dependency packages, and experiment outputs are not included.

## Code structure

```text
main.py
pnec/
    __init__.py
    model.py
    data.py
    engine.py
requirements.txt
README.md
```

`main.py` handles command-line arguments. `model.py` implements the spectral-spatial backbone, prototype bank, evidence construction, and reliability-aware calibration. `data.py` defines the three dataset configurations, preprocessing, and fixed splits. `engine.py` implements training, probability recovery, checkpoint loading, and evaluation.

## Installation

The reference environment is Linux x86_64, Python 3.8, PyTorch 1.13.1 with CUDA 11.7, and `mamba-ssm` 1.2.0. An NVIDIA CUDA GPU is required.

```bash
conda create -n pnec-mamba python=3.8 -y
conda activate pnec-mamba
python -m pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
python -m pip install -r requirements.txt
python -m pip install mamba-ssm==1.2.0 --no-build-isolation
```

If a matching Mamba wheel is unavailable, the last command builds its CUDA extension. This requires a compatible C++ compiler and the CUDA 11.7 toolkit, including `nvcc`; installing the PyTorch CUDA runtime alone does not provide the compiler. An existing compatible Mamba installation can also be used. The repository does not bundle platform-specific wheels.

## Datasets

Obtain the three datasets separately and place the original MAT files under `data/`:

```text
data/
    UP/
        PaviaU.mat
        PaviaU_gt.mat
    Houston/
        Houston.mat
        Houston_GT.mat
    HanChuan/
        WHU_Hi_HanChuan.mat
        WHU_Hi_HanChuan_gt.mat
```

The original fixed splits are generated directly from the ground truth. For each class, the code creates a separate `numpy.random.RandomState(12345)`, shuffles that class's flattened pixel indices, and selects the first 15 or 30 entries for training. All remaining labeled entries form the test split. This reproduces the six original index arrays exactly for the supplied dataset versions. Training seeds do not change these splits, so split files are not required.

To use existing fixed index files, pass `--split-dir /path/to/splits` with this layout:

```text
splits/
    PaviaU_15/
        train_array.npy
        test_array.npy
    Houston_15/
        train_array.npy
        test_array.npy
    Whuhi_hanchuan_30/
        train_array.npy
        test_array.npy
```

## Training

Run the following commands from the repository directory:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset UP
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset Houston
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset HanChuan
```

The default training seed is `202501`. To train all three datasets sequentially, or use all ten archived seeds:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset all
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset all --seeds all
```

The ten seeds are `202501,202502,202503,202504,202505,202506,202507,202508,202509,2025010`. A custom comma-separated list is accepted by `--seeds`.


```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset UP --epochs 300
CUDA_VISIBLE_DEVICES=0 python main.py --mode train --dataset all --epochs 300
```

With `--dataset all`, the override applies to all three datasets.

Training uses Adam with a constant learning rate of `3e-4`. The first ten epochs disable the evidence correction while retaining prototype updates and auxiliary supervision.

## Checkpoints and evaluation

Training creates the following files for each dataset and seed:

```text
checkpoints/
    UP/
        seed_202501/
            final.pth
            history.json
            metrics.json
            prediction.npy
        summary.json
```

Houston and HanChuan use the same structure under their respective names. `final.pth` stores the model parameters and prototype buffers from the last training epoch, together with the dataset, seed, and epoch number. Evaluation after training reloads this checkpoint and enables the complete evidence correction.

`history.json` records only the training epoch and loss. `metrics.json` reports the final checkpoint's OA, AA, and `100 * Kappa` on the fixed test split, and `prediction.npy` stores the full-scene predicted class IDs. `summary.json` aggregates the requested seeds.

To evaluate a locally trained checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode test --dataset UP
```

To evaluate a separately obtained checkpoint, place it in the corresponding `checkpoints/<dataset>/seed_<seed>/final.pth` location or specify its path:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode test --dataset Houston --checkpoint /path/to/Houston/final.pth --output-dir outputs/evaluation
```

## Acknowledgments

The fixed train/test split follows the MambaMoE sample-generation protocol used by the original implementation.

The state-space backbone is adapted from DiffMamba, as identified in the original implementation. The selective state-space implementation is provided by [Mamba](https://github.com/state-spaces/mamba).
