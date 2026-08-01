<!-- [tongtong] 22:45 修改运行入口：使用 train.py 训练、test.py 测试，删除原 main.py/engine.py。 -->
# DT-MIL

## Repository synchronization

每次 Git 更新都必须同时更新本地仓库和 GitHub 云端仓库，确保两端始终保持一致。提交本地改动后，请及时执行 `git push`；开始工作或同步他人改动前，请先执行 `git pull`。

This repository provides a PyTorch implementation of DT-MIL for multi-instance learning on amorphous configuration images.

![](./figs/fig1.png)

## Installation
### Dependencies
* Python 3.6
* PyTorch >= 1.5.0
* einops
* numpy
* scipy
* sklearn
* openslide
* albumentations
* opencv
* efficientnet_pytorch
* yacs


### Compiling
```shell script
cd ./models/ops
bash ./make.sh
# unit test (should see all checking is True)
python3 test.py
```

## Usage

### Inference


```shell script
python train.py --epochs 50 --output_dir ./results/amorphous_train
python test.py --checkpoint ./results/amorphous_train/checkpoint_best.pth
```

### Note for data

For the amorphous dataset, run `script/1_split_amorphous.py`,
`script/2_extract_feature.py`, `script/3_merge_patch_feat.py`, and
`script/4_split_dataset.py` in order.

Amorphous configuration image data and generated features are stored in the `./data` folder.


## Disclaimer

This tool is for research purposes only.

This is not an official Tencent product.
