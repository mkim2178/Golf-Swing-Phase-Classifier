# Golf-Swing-Phase-Classifier

## Project Overview

The goal of this project is to build a convolutional neural network from scratch using PyTorch to classify four phases of a golf swing: address, top, impact, and finish.

The project focuses on understanding the complete computer vision workflow, including creating a custom image dataset, splitting the data at the swing level, building and training a CNN, validating model performance, and evaluating trained models on a held-out test set.

Rather than relying on a pretrained architecture, the model was designed manually to better understand the fundamental structure and training process of convolutional neural networks.

## Dataset

The dataset used in this project is available on Kaggle: [Golf Swing Phase Image Dataset](https://www.kaggle.com/datasets/mkim2178/golf-swing-phase-image-dataset).

The dataset consists of 120 manually labeled images extracted from 30 golf swings across three recording settings. The dataset is split at the swing level into training (72 images), validation (24 images), and testing (24 images) subsets to prevent data leakage.

Download and extract the dataset, then place the `data` directory in the project root.

Here's the expected directory structure:
```text
data/
├── address/
├── top/
├── impact/
└── finish/
```

## How to Run

### Install Dependencies

This project was developed using Python 3.11, with all models trained and evaluated on a CPU. Automatic CUDA device selection is implemented, but CUDA compatibility has not been tested.

It is recommended to create and activate a virtual environment before installing the dependencies:

For macOS/Linux:
```bash
python -m venv .venv
source .venv/bin/activate
```

For Windows (activating venv):
```bash
python -m venv .venv
.venv\Scripts\activate
```

Install the required Python packages:
```bash
pip install -r requirements.txt
```

### Train the Model
Before executing `train.py`, create a `models` directory in the project root if it does not already exist:
```bash
mkdir models
```

Run the training script:
```bash
python src/train.py
```

The best model checkpoint for the selected random seed will be saved in the `models` directory (the default random seed is `42`).

To train a model with a different random seed, modify `RANDOM_SEED` in `train.py`.

### Test a Trained Model
In `test.py`, set `MODEL_SEED` to the seed number of an existing trained model in the `models` directory.

Make sure the corresponding checkpoint file already exists before running the test script.

Run the testing script:
```bash
python src/test.py
```

The script will report the test loss and accuracy and visualize correct and incorrect predictions.

## Experimental Results

The same CNN architecture was trained using four different random seeds while keeping the dataset split and hyperparameters fixed.

| Random Seed | Test Loss | Test Accuracy |
| --- | ---: | ---: |
| 9 | 0.3236 | 83.33% |
| 42 | 0.2258 | 100.00% |
| 123 | 0.3426 | 91.67% |
| 990099 | 0.3086 | 100.00% |
| **Mean** | **0.3002** | **93.75%** |

Due to the limited dataset size and variation, these results should not be interpreted as evidence of strong generalization to unseen golfers or recording environments.