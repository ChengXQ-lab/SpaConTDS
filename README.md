# SpaConTDS

SpaConTDS: A multimodal contrastive learning framework for identifying spatial domains by applying tuple disturbing strategy


## Overview

**SpaConTDS** is a method that combines reinforcement learning with self-supervised multimodal contrastive learning. It constructs positive/negative samples using data augmentation and pseudo-label tuple perturbation strategy, to learn fused representations that capture global semantics and interactions between modalities. It also adapts the mode’s hyperparameters through reinforcement learning. Additionally, it is capable of integrating multiple tissue sections and correcting batch effects without prior alignment.  SpaConTDS can effectively learn the fused represen-tations of multimodal data, providing researchers with a versatile analytical tool that is suitable for a wide range of tasks.
 

## Installation
1. Create conda environment. 
```conda create -n SpaConTDS python=3.9.23```
```conda activate SpaConTDS```

2. Install pytorch & pyG
Install according to your own CUDA version.
-```pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 -f https://download.pytorch.org/whl/torch_stable.html```
-```pip install torch-geometric==2.2.0 -f https://data.pyg.org/whl/torch-2.0.0+cu117.html```
-```pip install torch-sparse==0.6.16+pt113cu117 -f https://data.pyg.org/whl/torch-1.13.0+cu117.html```
-```pip install torch-scatter==2.1.0+pt113cu117 -f https://data.pyg.org/whl/torch-1.13.0+cu117.html```

3. Install required package
```pip install -r ./requirements.txt```


## Get Started

see `./Her2ST_tutorial.ipynb`

We provide the experiment scripts of SpaConTDS under the folder `./scripts`. You can reproduce the experiment results by using `.JSON` file in `./scripts`.
