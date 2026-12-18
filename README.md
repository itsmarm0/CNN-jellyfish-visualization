# JellyVision (Jellyfish Classification & CNN Interpretability)

A PyTorch computer vision project for classifying six jellyfish species and examining how convolutional networks process underwater imagery. Building on the original academic CNN, this project introduces reproducible dataset preparation, source-aware evaluation, model comparison, feature-map visualization and class-specific Grad-CAM explanations.

![JellyVision actual experiment results and feature visualizations](examples/portfolio_preview.png)

## Technical features

- Custom four-stage CNN with batch normalization, spatial dropout and adaptive pooling.
- Source-family-aware train/validation/test splits to reduce leakage from offline augmented copies.
- Deterministic validation and test preprocessing; augmentation applied only to training.
- Validation-based checkpoint selection, per-class metrics and confusion matrices.
- Layer-level activation visualization and Grad-CAM for class-specific attribution.
- Transfer-learning comparison using frozen ImageNet ResNet-18 features and a logistic regression classifier.
- Reusable training and inference modules, saved model weights, experiment manifests, a companion Jupyter notebook, automated tests and continuous integration.

## Dataset

[Jellyfish Types Dataset](https://www.kaggle.com/datasets/anshtanwar/jellyfish-types) by Ansh Tanwar, used through the six class archives in this repository.

| Class | Scientific name |
| --- | --- |
| Barrel jellyfish | Rhizostoma pulmo |
| Blue jellyfish | Cyanea lamarckii |
| Compass jellyfish | Chrysaora hysoscella |
| Lion's mane jellyfish | Cyanea capillata |
| Mauve stinger | Pelagia noctiluca |
| Moon jellyfish | Aurelia aurita |

The archives contain 900 images, including 319 original filenames and 581 offline augmented variants. Source families are grouped using the augmentation filenames; exact decoded-pixel duplicates and orphan variants are excluded where applicable. The held-out partitions contain originals only.

| Training | Validation | Test |
| ---: | ---: | ---: |
| 630 images (originals and variants) | 48 originals | 48 originals |

See [dataset summary](examples/cnn/dataset_summary.json), [split manifest](examples/cnn/split_manifest.csv) and [experiment methodology](docs/methodology.md). The split mitigates identifiable duplication; it cannot guarantee all related photographs are isolated.

## Results

Actual CPU experiment using the same held-out test manifest for both model variants.

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Majority-class accuracy baseline | 18.75% | — |
| Custom CNN (trained from scratch) | 54.17% (26/48) | 0.538 |
| Frozen ResNet-18 + logistic regression | 81.25% (39/48) | 0.816 |

The custom CNN was trained for 15 epochs, with epoch 7 selected by validation macro-F1. Its compact architecture has 312,030 trainable parameters. Transfer learning improves accuracy by 27.08 percentage points **on this particular split**; it uses external ImageNet pretraining. This comparison was added after the CNN experiment and is exploratory.

The old notebook reports about 70% accuracy, but that figure is not comparable because its split did not isolate augmentation families and its test transformation was randomized. The new results are from a more carefully separated protocol, not evidence of a direct improvement over that historical metric.

[Custom CNN metrics](examples/cnn/metrics.json) · [Transfer metrics](examples/transfer/metrics.json) · [CNN test predictions](examples/cnn/test_predictions.csv) · [Transfer test predictions](examples/transfer/test_predictions.csv)

### Training and classification analysis

![Custom CNN training and validation curves](examples/training_curves.png)

![Custom CNN test confusion matrix](examples/confusion_matrix.png)

### Model interpretability

![Feature maps from four convolutional layers](examples/feature_maps.png)

![Actual first held-out sample, Grad-CAM overlay and class scores](examples/prediction.png)

The first held-out sample is a Moon jellyfish that the custom CNN incorrectly classifies as Compass. This intentionally non-cherry-picked example illustrates error analysis. Feature maps and Grad-CAM are visual explanations of model activity, not proof of species-specific biology or pixel-level segmentation.

## Getting started

Python 3.12 is recommended. From the repository root, create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows: `.venv\Scripts\Activate.ps1`  
macOS/Linux: `source .venv/bin/activate`

For a CPU-only installation:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The dataset reader finds the six named ZIP archives anywhere under the data directory, including the existing repository class folders. It also accepts extracted class folders named exactly as the archive stems. Do not remove the existing dataset files. The update archive itself does not include the dataset; download it from the original source or keep the archives already in this repository.

### Train the custom CNN

```bash
python -m jellyvision.train --data . --output runs/experiment --epochs 15 --seed 42
```

### Generate experiment reports

```bash
python -m jellyvision.report --data . --run runs/experiment --output runs/plots
```

### Classify and explain a new image

The included checkpoint is from the actual training run.

```bash
python -m jellyvision.explain --checkpoint examples/cnn/best_model.pt --image path/to/jellyfish.jpg
```

Outputs: prediction JSON, model score chart, Grad-CAM overlay, and feature maps. Scores are softmax values, not calibrated probabilities.

### Transfer-learning comparison

Install the matching CPU torchvision wheel and optional requirements. Pretrained ResNet-18 weights download separately (approximately 45 MB); the frozen backbone is not duplicated in this repository.

```bash
python -m pip install torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-transfer.txt
python -m jellyvision.transfer evaluate --data . --output runs/transfer
```

Predict with the included logistic regression head:

```bash
python -m jellyvision.transfer predict --image path/to/jellyfish.jpg --head examples/transfer/linear_head.npz
```

### Tests

```bash
python -m unittest discover -s tests -v
```

The 15 core tests cover split integrity, archive loading, deterministic evaluation, gradient flow, model shapes, hook cleanup, feature-map extraction and checkpoint round-tripping.

## Repository structure

```text
jellyvision/               # Modular ML pipeline
  data.py                 # Input, family grouping, splits, preprocessing
  model.py                # Custom CNN
  train.py                # Experiment loop and evaluation
  explain.py              # Prediction, activations and Grad-CAM
  report.py               # Training & confusion plots
  transfer.py             # Frozen feature transfer baseline
examples/                 # Saved checkpoints, figures, reports, predictions
tests/                    # Automated regression tests
docs/                     # Methodology
scripts/                  # Portfolio preview generator
.github/workflows/         # CI
JellyVision_Experiment.ipynb # New companion notebook
```

Original academic notebook, species folders, documentation and sample outputs are retained.

## Limitations and next steps

The evaluation uses just 48 held-out original images, and each class has 6–9 test samples. Filename grouping and exact-pixel hashing do not rule out all near-duplicates, biases or source overlap. Pretraining may introduce additional unmeasured overlap. Real-world generalization and confidence calibration have not been established. The model is a research/education prototype, not a biological identification service.

Next steps: perceptual duplicate auditing, repeated grouped cross-validation, independent image collection, fine-tuning with validation-only model selection, and calibration/error analysis.

## Technologies

Python · PyTorch · torchvision · NumPy · Pillow · scikit-learn · Matplotlib · Convolutional Neural Networks · Transfer Learning · Grad-CAM · Computer Vision · Explainable AI
