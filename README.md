# Finger Vein Recognition using Patch-based Convolutional Autoencoder

This repository provides a Python implementation of a patch-based convolutional autoencoder (P-CAE) for unsupervised finger vein representation learning and recognition. 

Associated publication:
[]
(https://ieeexplore.ieee.org/document/10345775)

## Installation

Clone the repository and install the required dependencies. 

```bash
git clone https://github.com/tuci/finger_vein_recognition
cd finger_vein_recognition
conda create -n finger_vein python=3.11
conda activate finger_vein
pip install -r requirements.txt
```

## Datasets
The following finger vein datasets are supported:

| Dataset | Device argument |
| --- | --- |
| University of Twente Finger Vein Pattern Dataset (UTFVP) | `UT` |
| Shandong University Multimodal Biometric Dataset (SDUMLA-HMT) | `SD` |
| Peking University Finger Vein Dataset (PKU) | `PKU` |

The datasets are not included in this repository and must be obtained separately from their respective providers.

## Database Generation

### Training Database

Generate a database containing image patches for P-CAE training

Example:
```bash
python generate_database.py \
    --datapath /path/to/dataset/ \
    --dbpath /path/to/database/ \
    --numsubject 40 \
    --patch_size 65 \
    --device ut
```
Arguments:

| Argument | Description |
| --- | --- |
| `--datapath` | Path to the input dataset |
| `--dbpath` | Output database directory |
| `--numsubject` | Number of subjects |
| `--patch_size` | Image patch size |
| `--slide` | Sliding window step size |
| `--device` | Dataset identifier |

### Evaluation Database

Generate databases for mated and nonmated finger vein image pairs for evaluation.

Example:
```bash
python generate_eval_database.py \
    --imagepath /path/to/dataset/ \
    --dbpath /path/to/database/ \
    --nSample 20 \
    --nObject 3 \
    --device ut \
    --finealign
```

Arguments:

| Argument | Description |
| --- | --- |
| `--imagepath` | Path to the input dataset |
| `--dbpath` | Output database directory |
| `--nSample` | Number of samples |
| `--nObject` | Number of nonmated pairs per mated pair |
| `--device` | Dataset identifier |
| `--finealign` | Enable fine image alignment |
| `--correctEdges` | Enable edge correction |

## Training

Train the P-CAE. 

Example: 
```bash
python train.py \
    --database /path/to/training/database/ \
    --savepath /path/to/results/folder/ \
    --modelfolder /path/to/model/folder/ \
    --num_epochs 50 \
    --batch_size 64 \
    --lr 1e-4 \
    --weight_decay 1e-8 \
    --seed 42
```

Arguments:

| Argument | Description | Default |
| --- | --- | --- |
| `--database` | Path to training and validation databases | Required |
| `--savepath` | Output directory for figures | Required |
| `--modelfolder` | Output directory for model checkpoints | Required |
| `--num_epochs` | Number of training epochs | 50 |
| `--batch_size` | Batch size | 64 |
| `--lr` | Learning rate | 1e-4 |
| `--weight_decay` | Weight decay | 1e-8 |
| `--seed` | Random seed | 42 |

## Evaluation

Evaluate the verification performance. 

Example:

```bash
python evaluate.py \
    --database /path/to/evaluation/database \
    --modelfile /path/to/model/file/ \
    --savefolder /path/to/saved/files/
```


The evaluation produces:

- Mated and non-mated similarity scores.
- Similarity score histograms.
- Receiver operating characteristic (ROC) curve data.
- Equal error rate (EER).
- Area under the ROC curve (AUC).

## Citation
If you use this repository in your research, please cite the 
Exploring the Untapped Potential of Unsupervised Representation
Learning for Training Set Agnostic Finger Vein Recognition (https://ieeexplore.ieee.org/document/10345775)