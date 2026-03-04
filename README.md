# ASR-NeSurf

### [Paper](https://doi.org/10.1016/j.displa.2025.103000)

This is the official repo for the implementation of *ASR-NeSurf is a neural-field-based method that reconstructs the deforming surgical sites with stereo endoscope videos* by **Qian Zhang, Jianping Lv, Jia Gu, Yingtian Li, Wenjian Qin**. Code organization and subsequent technical support are managed by **Wenyuan Huang**.

<img src="media/pipeline.jpg" alt="Pipeline" style="zoom:15%;" />

## Visualization

The visualization of the 3D mesh model observed from the base viewpoint:

<img src="media/visualization.jpg" alt="Visualization" style="zoom:15%;" />

## Setup

We recommend using Miniconda to set up the environment.

```sh
# Create conda environment
conda create -n endosurfAT python=3.9
conda activate endosurfAT

# Install packages
pip install torch torchvision --extra-index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Dataset and checkpoints

* Follow [this instruction](data/endonerf/README.md) to prepare ENDONERF dataset.
* Follow [this instruction](data/scared2019/README.md) to prepare SCARED2019 dataset.
* Follow [this instruction](data/hamlyn/README.md) to prepare HAMLYN dataset.

## Training

Use `src/trainer/trainer_endosurfAT.py` for training. You can find all configurations in `configs/endosurfAT` and training commands in `scripts.sh`. 

``` sh
# Train EndoSurf on pulling_soft_tissues
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_pull.yml --mode train
# Train EndoSurf on cutting_tissues_twice
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_cut.yml --mode train
# Train EndoSurf on scared2019_dataset_1_keyframe_1
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d1k1.yml --mode train
# Train EndoSurf on scared2019_dataset_2_keyframe_1
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d2k1.yml --mode train
# Train EndoSurf on scared2019_dataset_3_keyframe_1
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d3k1.yml --mode train
# Train EndoSurf on scared2019_dataset_6_keyframe_1
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d6k1.yml --mode train
# Train EndoSurf on scared2019_dataset_7_keyframe_1
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py --cfg configs/endosurfAT/baseline/base_d7k1.yml --mode train
```

## Test

After training, run `src/trainer/trainer_endosurfAT.py` with `test` mode to evaluate reconstruction results on the test set. You can test 2D images with `--mode test_2d`, 3D meshes with `--mode test_3d`, or both results with `--mode test`. Example of testing EndoSurf on case `pulling_soft_tissues` is:

```sh
# Evaluate all results
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode test

# Evaluate 2D images only
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode test_2d

# Evaluate 3D meshes only
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode test_3d
```

You can also generate reconstruction results of all video frames with `--mode demo`.

```sh
# Demonstrate all results
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode demo

# Demonstrate 2D images only
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode demo_2d

# Demonstrate 3D meshes only
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode demo_3d
```

To render 2D images and 3D meshes of all frames (e.g. GIFs in demo), use mode `--mode demo`.

```sh
# Render both images and meshes
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode demo

# Render 2D images only
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode demo_2d

# Render 3D meshes only
CUDA_VISIBLE_DEVICES=0 python src/trainer/trainer_endosurfAT.py \
    --cfg configs/endosurf/baseline/base_pull.yml --mode demo_3d
```

## Citation

Our code is adapted from [EndoSurf](https://github.com/Ruyi-Zha/endosurf), [NeAT](https://github.com/xmeng525/NeAT). We thank the authors for their excellent works.

If you use this code for your research, please cite our papers:

```
@article{ZHANG2025103000,
title = {ASR-NeSurf: Alleviating structural redundancy in neural surface reconstruction for deformable endoscopic tissues by validity probability},
journal = {Displays},
volume = {88},
pages = {103000},
year = {2025},
issn = {0141-9382},
doi = {https://doi.org/10.1016/j.displa.2025.103000},
url = {https://www.sciencedirect.com/science/article/pii/S014193822500037X},
author = {Qian Zhang and Jianping Lv and Jia Gu and Yingtian Li and Wenjian Qin}
}
```

## Acknowledgements

This work was supported in part by the Ministry of Science and Technology’s key research and development program (2023YFF0723400), National Natural Science Foundation of China (No. 52475038), Guangzhou Science and Technology Planning Program(No. 202201020518), Shenzhen-Hong Kong Joint Lab on Intelligence Computational Analysis for Tumor lmaging (E3G111), and the Youth Innovation Promotion Association CAS (2022365).