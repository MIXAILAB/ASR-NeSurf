# Download and preprocess HAMLYN dataset

Download the HAMLYN dataset used in [Forplane and Lerplane](https://github.com/Loping151/ForPlane) to extract data. Put or link folders of the following cases into `data/hamlyn/dataset` folder.

* hamlyn_seq1
* hamlyn_seq2
* hamlyn_seq3
* hamlyn_seq4
* hamlyn_seq5
* hamlyn_seq6
* hamlyn_seq7

`data/hamlyn/dataset` should be as organized in the following structure.

```sh
├── data
│   ├── hamlyn
│   │   ├── dataset
│   │   │   ├── hamlyn_seq1
│   │   │   │   ├── depth
│   │   │   │   ├── gt_depth
│   │   │   │   ├── gt_depth_unit16
│   │   │   │   ├── gt_masks
│   │   │   │   ├── images
│   │   │   │   ├── masks
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq2
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq3
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq4
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq5
│   │   │   │   ├── ...
│   │   ├── ...
```

Preprocess the dataset with `data/hamlyn/preprocess.py`. It scales and transforms the scene into a unit sphere, similar to [NeuS](https://github.com/Totoro97/NeuS/tree/main/preprocess_custom_data). It also produces masks based on the validation area of depth maps (results saved in `data/hamlyn/*`). A `*.pkl` file is also generated in `data/data_info/hamlyn` to save all information about the dataset. Add `--show` to visualize results.

```sh
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq1  --info_dir data/data_info/hamlyn  # --show
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq2  --info_dir data/data_info/hamlyn  # --show
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq3  --info_dir data/data_info/hamlyn  # --show
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq4  --info_dir data/data_info/hamlyn  # --show
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq5  --info_dir data/data_info/hamlyn  # --show
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq6  --info_dir data/data_info/hamlyn  # --show
python data/hamlyn/preprocess.py --dset_dir data/hamlyn/dataset/hamlyn_seq7  --info_dir data/data_info/hamlyn  # --show
```

The overall data directory should be organized in the following structure.

```sh
├── data
│   ├── data_info
│   │   ├── hamlyn
│   │   │   ├── hamlyn_seq1.pkl
│   │   │   ├── hamlyn_seq2.pkl
│   │   │   ├── hamlyn_seq3.pkl
│   │   │   ├── hamlyn_seq4.pkl
│   │   │   ├── hamlyn_seq5.pkl
│   │   │   ├── hamlyn_seq6.pkl
│   │   │   ├── hamlyn_seq7.pkl
│   ├── hamlyn
│   │   ├── dataset
│   │   │   ├── hamlyn_seq1
│   │   │   │   ├── gt_pcd
│   │   │   │   │   ├── ...
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq2
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq3
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq4
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq5
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq6
│   │   │   │   ├── ...
│   │   │   ├── hamlyn_seq7
│   │   │   │   ├── ...
│   │   ├── ...
│   ├── ...
```
