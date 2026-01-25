# CNN-jellyfish-visualization 🪼

A Convolutional Neural Network trained on a custom Jellyfish dataset, designed to classify jellyfish species.  
Beyond classification, the project focuses on interpreting the internal behavior of CNNs by visualizing the activations of different layers for any input image.

The goal is to provide an intuitive understanding of:

1) What early layers learn (edges, simple patterns)  
2) What intermediate layers capture (textures, shapes)  
3) What deeper layers represent (high‑level semantic features)

## About Dataset
Source: https://www.kaggle.com/datasets/anshtanwar/jellyfish-types?resource=download

This dataset contains approximately 900 images of jellyfish, divided into six different classes/species:

- Moon jellyfish (Aurelia aurita)
- Barrel jellyfish (Rhizostoma pulmo)
- Blue jellyfish (Cyanea lamarckii)
- Compass jellyfish (Chrysaora hysoscella)
- Lion’s mane jellyfish (Cyanea capillata)
- Mauve stinger (Pelagia noctiluca)


## Project Notes and Observations

In this project, the following libraries were used: **PyTorch**, **Matplotlib**, **PIL**, and **os**.

### Model Performance and Learning Behavior

- The CNN model successfully learned meaningful features:
  - **Early layers:** edges  
  - **Intermediate layers:** textures  
  - **Deep layers:** full structures and species‑specific characteristics  

- The **70% accuracy** on the test set indicates that the model was able to capture important visual patterns.

- The visualization of **feature maps** confirms what type of information each layer processes, showing that the learning progression is natural and correct.

- Different jellyfish species produce **distinct activation patterns** in the deeper layers, demonstrating that the model has learned species‑specific features.
