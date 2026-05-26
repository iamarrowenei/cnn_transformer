# CIFAR-10: CNN vs Vision Transformer (ViT)

This repository contains a single Jupyter notebook, `cifar10_cnn_vit.ipynb`, which trains and compares two image classifiers on the CIFAR-10 dataset: a convolutional neural network (CNN) tuned using Keras Tuner, and a Vision Transformer (ViT) implemented from scratch using TensorFlow / Keras layers.

## Notebook overview

- File: `cifar10_cnn_vit.ipynb`
- Goals:
  - Load and inspect the CIFAR-10 dataset.
  - Perform basic EDA (image grid, class distributions).
  - Build and tune a CNN using Keras Tuner (Random Search).
  - Implement a Vision Transformer (patch extraction, multi-head self-attention, transformer blocks).
  - Train both models, visualize training curves, and evaluate on the test set.
  - Compare final metrics (loss, accuracy, precision, recall) and discuss differences.

## Key findings (from the notebook)

- The notebook reports that the tuned CNN achieved higher performance than the ViT on CIFAR-10 when trained from scratch under the shown configurations (example reported numbers in the notebook: CNN accuracy ~86.24% vs ViT accuracy ~65.47%).
- Notes in the notebook explain that ViTs typically require much more training data or pretraining to match CNNs on smaller datasets like CIFAR-10.

## Requirements

The notebook is built with Python and TensorFlow/Keras. The following libraries are used (common names given; see `requirements.txt` for a pinned list):

- Python 3.8+ (recommended)
- tensorflow (tested with TF 2.9+ / 2.10+)
- keras-tuner
- pandas
- numpy
- matplotlib
- scikit-learn
- jupyter (or jupyterlab / notebook)

Note: If you plan to train on GPU, install a GPU-enabled TensorFlow compatible with your CUDA/cuDNN versions.

## Installation (macOS / zsh)

1. Create and activate a virtual environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Launch Jupyter Notebook or JupyterLab and open `cifar10_cnn_vit.ipynb`:

```bash
jupyter notebook cifar10_cnn_vit.ipynb
# or
jupyter lab
```

## How to run

- The notebook is organized into sequential cells. Run cells from top to bottom.
- The CIFAR-10 dataset is downloaded automatically using `tensorflow.keras.datasets.cifar10.load_data()`.
- The CNN hyperparameter tuning step uses Keras Tuner (RandomSearch). The notebook installs `keras-tuner` inline; if you prefer, install it beforehand.
- Training the CNN and ViT models can take a long time on CPU. Use a GPU runtime if available.

### Quick tips to speed up experiments

- Reduce the number of epochs or the dataset sample size while iterating.
- For the tuner, reduce `max_trials` or the number of epochs used in the search.
- Use Google Colab or a local machine with an NVIDIA GPU and a compatible TensorFlow build for full experiments.

## Expected outputs

- Model summaries for the CNN and ViT.
- Training history plots (loss, accuracy, precision, recall) for both models.
- Final evaluation metrics printed for both models (loss, accuracy, precision, recall).

## Reproducibility notes and assumptions

- The notebook uses raw CIFAR-10 images (32x32). The ViT implementation in the notebook uses patching and a small transformer configuration which may be suboptimal for such small images. The observed lower ViT performance is consistent with the note that ViTs typically require much larger data or pretraining.
- The README and `requirements.txt` list reasonable dependency versions, but your environment may differ. If you run into compatibility issues, try a recent TensorFlow release (e.g., 2.10+) or create a fresh virtual environment before installing dependencies.

## Files added

- `README.md` (this file)
- `requirements.txt` (dependency list)

## Next steps (suggested)

- Add a small script to run the notebook end-to-end (nbconvert or papermill) for reproducible experiments.
- Save the tuned CNN model and ViT weights to disk after training so results can be inspected later without retraining.
- Add a small `results/` folder and a README section describing how to store and compare checkpoints and metric logs.

If you'd like, I can also create a short script to run the notebook headlessly or add a `results/` folder and model-saving cells. Let me know which you'd prefer.