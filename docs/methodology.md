# Experiment methodology

## Data provenance and leakage prevention

Dataset source: [Jellyfish Types Dataset by Ansh Tanwar](https://www.kaggle.com/datasets/anshtanwar/jellyfish-types), accessed through the six class ZIP archives already present in the original GitHub repository. The new code does not redistribute these archives. Existing dataset files and documentation must be retained. Verify the source dataset's image and redistribution terms before republishing imagery or weights beyond the existing academic portfolio.

The archives contain 900 files: 319 filenames without the `aug-` prefix and 581 offline augmented variants. A filename such as `aug-17-24.jpg` is assigned to the same within-class source family as `24.jpg`. Original filenames are lowercased and extensions removed. Families without originals are excluded. Exact duplicate decoded original pixels (including dimensions) cause the corresponding families to be excluded, even across classes. Exact byte/pixel-equivalent variants cannot appear in multiple partitions. This does not detect all perceptual duplicates, mislabeled examples or shared photographers/scenes.

The stratified family split (seed 42) assigns approximately 15% of each class's remaining original source families to validation, another 15% to test, and the rest to training. Only training uses offline augmented copies. Validation and test contain only originals; online random flipping and small rotations also apply only during training. The exported split_manifest.csv is the definitive file assignment. The fixed split is useful for comparison, not a substitute for external validation.

## Custom CNN architecture and training

The CNN has four convolutional stages (24, 48, 96, 128 channels) with batch normalization, ReLU, max pooling and spatial dropout. Adaptive average pooling produces a 3×3 representation before a compact two-layer classifier. It accepts different image sizes; the captured experiment uses 96×96 RGB, ImageNet channel normalization, AdamW (0.001 learning rate, 0.0005 weight decay), cosine annealing, batch size 32, 15 epochs, seed 42. The checkpoint with greatest validation macro-F1 is selected, with test inference performed after checkpoint selection. Loss is weighted by sample count.

## Transfer-learning comparison

A frozen torchvision ResNet-18 with ImageNet-1K V1 weights embeds 224×224 square-resized images using ImageNet channel normalization. A logistic regression classifier with C=10 fits L2-normalized features of the same training split. No test examples participate in fitting. The transfer comparison was added after the custom CNN experiment, so both results are exploratory and should not be treated as independent confirmation. Pretraining introduces external data and potential unknown overlap. No hyperparameter tuning on the reported test scores is performed.

## Explainability

Forward hooks capture post-ReLU activations from each custom CNN block. The four channels with highest spatial standard deviation are displayed per layer, independently scaled for visualization. This is an illustrative selection, not a measure of importance or proof that channels encode biological structures.

Grad-CAM calculates gradients of the chosen class logit with respect to the last block's post-ReLU activations, averages gradients spatially, weights channels, applies ReLU, and upsamples the resulting map. It describes the model's coarse attribution, not an object segmentation or causal proof. The example uses the first held-out test record in deterministic manifest order—even if its label is wrong. Softmax scores are not calibrated probabilities.

## Evaluation and constraints

Report accuracy, macro-F1, balanced accuracy, per-class precision/recall/F1 and confusion matrix. The majority-class baseline predicts the most frequent training label. The test contains only 48 original images (6–9 per class); uncertainty is substantial and there is no independent collection or prospective validation. Do not claim biological identification accuracy in the wild or safety-critical suitability. The original notebook's reported 70% is not directly comparable: it used random splitting of files, potentially overlapping augmentation families, the same augmentation policy for test images, and monitoring of test metrics each epoch.

The captured run used Python 3.12, PyTorch 2.7.1 CPU; GPU determinism and GitHub Actions were not verified. The custom CNN checkpoint contains tensor weights and class metadata; load using weights_only=True. The transfer head is a NumPy archive without pickle; recreate the frozen public backbone from torchvision.
