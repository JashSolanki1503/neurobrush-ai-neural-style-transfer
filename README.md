# Neural Style Transfer (NST) — From Fundamentals to AdaIN

Transform ordinary images into artistic masterpieces using Deep Learning and Neural Style Transfer.

Neural Style Transfer (NST) is a computer vision technique that combines the **content of one image** with the **artistic style of another image** to generate a new stylized image.

This project explores the fundamentals of Neural Style Transfer, including Gram Matrices, Content Loss, Optimization-Based NST, Feed-Forward NST, and Adaptive Instance Normalization (AdaIN). It then implements an AdaIN-based Neural Style Transfer system using a pretrained VGG encoder and a trainable decoder.

---

## Table of Contents

1. [Introduction to Neural Style Transfer](#1-introduction-to-neural-style-transfer)
2. [Understanding Gram Matrix](#2-understanding-gram-matrix)
3. [Understanding Style Loss](#3-understanding-style-loss)
4. [Understanding Content Loss](#4-understanding-content-loss)
5. [Approaches to Neural Style Transfer](#5-approaches-to-neural-style-transfer)
   - [Optimization-Based NST](#51-optimization-based-nst)
   - [Feed-Forward Per-Style NST](#52-feed-forward-per-style-nst)
   - [Adaptive Instance Normalization (AdaIN)](#53-adaptive-instance-normalization-adain)
6. [Comparison of NST Approaches](#6-comparison-of-nst-approaches)
7. [Proposed Approach — AdaIN](#7-proposed-approach--adain)
8. [Neural Network Architecture](#8-neural-network-architecture)
9. [Project Structure](#9-project-structure)
10. [Technologies Used](#10-technologies-used)
11. [Training Strategy](#11-training-strategy)
12. [Installation and Execution](#12-installation-and-execution)
13. [Results and Demonstration](#13-results-and-demonstration)
14. [Deployment](#14-deployment)
15. [Future Improvements](#15-future-improvements)
16. [References](#16-references)

---

## 1. Introduction to Neural Style Transfer

Neural Style Transfer is a deep learning technique that generates a new image by combining two different aspects of two input images:

- **Content Image:** Provides the semantic information, objects, and overall structure of the generated image.
- **Style Image:** Provides artistic characteristics such as textures, patterns, colors, and visual appearance.

The objective is to preserve the meaningful content of the original image while transferring the visual characteristics of the reference style image.

For example:

- Content Image: A photograph of a dog.
- Style Image: Vincent van Gogh's *The Starry Night*.
- Generated Image: A dog photograph transformed into a painting with the artistic appearance of *The Starry Night*.

![Neural Style Transfer: Content + Style = Generated Image](assets/images/nst-introduction.png)

To understand how Neural Style Transfer works, we first need to understand two important concepts: **Gram Matrix and Content Loss.**

## 2. Understanding Gram Matrix

A Gram Matrix is used in traditional Neural Style Transfer to capture the relationships between different feature maps extracted by a pretrained CNN such as VGG19.

A single feature map cannot fully represent the relationships between different visual patterns. Therefore, the Gram Matrix measures how strongly different feature maps are correlated with each other.

### Step 1: Extract Feature Maps

Pass the style image through a pretrained VGG network.

The network extracts multiple feature maps representing different visual patterns.

Suppose we obtain four feature maps:

- F1
- F2
- F3
- F4

Each feature map represents a different learned visual pattern.

### Step 2: Reshape Feature Maps

Suppose the feature tensor has dimensions:

`C × H × W`

Reshape it into:

`F ∈ R^(C × HW)`

Here:

- C represents the number of channels.
- H represents feature-map height.
- W represents feature-map width.
- Each row represents one flattened feature map.

### Step 3: Calculate Gram Matrix

The Gram Matrix is calculated using:

\[
G = FF^T
\]

The resulting matrix has dimensions:

\[
G \in \mathbb{R}^{C \times C}
\]

Each element represents the correlation between two feature maps.

### Why Do We Need a Gram Matrix?

Artistic style is not simply a collection of individual pixel values. It involves relationships between visual patterns, textures, and features.

The Gram Matrix captures these feature correlations and provides a representation of the image's style.

### Numerical Example

The following illustration demonstrates individual feature maps, their flattened representation, Gram Matrix calculation, and the resulting correlation matrix.

![Gram Matrix Explanation](assets/images/gram-matrix.jpeg)

## 3. Understanding Style Loss

Style Loss measures how different the artistic styles of two images are.

In traditional Neural Style Transfer, we calculate the Gram Matrices of the generated image and the reference style image.

Let:

- \(G_g\) = Gram Matrix of generated image features.
- \(G_s\) = Gram Matrix of style image features.

The style loss is:

\[
L_s = \sum_l \|G_g^l-G_s^l\|_F^2
\]

Here:

- \(l\) represents the selected VGG layers.
- \(\|\cdot\|_F\) represents the Frobenius norm.

The objective is to minimize the difference between the style representations of the generated and reference images.

**Important:** Gram-matrix-based style loss belongs to the traditional NST formulation. Our AdaIN implementation uses a different style-loss formulation based on channel-wise mean and standard deviation.

## 4. Understanding Content Loss

Content Loss measures how much the generated image differs from the original content image in terms of high-level feature representations.

Both images are passed through the same pretrained VGG network.

Let:

- \(F_c\) = Feature representation of the content image.
- \(F_g\) = Feature representation of the generated image.

The content loss is:

\[
L_c = \|F_g-F_c\|_2^2
\]

The objective is to minimize the difference between their feature representations.

This helps preserve the semantic structure and important objects of the original content image.

### Numerical Example

The following illustration demonstrates feature extraction from both images, feature-map comparison, and the calculation of Content Loss.

![Content Loss Calculation](assets/images/content-loss.jpeg)

---

## 5. Approaches to Neural Style Transfer

Neural Style Transfer has evolved through different approaches to improve image quality, flexibility, and generation speed.

We will understand three important approaches:

1. Optimization-Based NST
2. Feed-Forward Per-Style NST
3. Adaptive Instance Normalization (AdaIN)

### 5.1 Optimization-Based NST

Optimization-Based NST is one of the original approaches to Neural Style Transfer.

In this approach, the generated image itself is treated as an optimizable variable.

**Working Process:**

1. Take a content image and a style image.
2. Initialize the generated image using the content image.
3. Pass the content, style, and generated images through a pretrained and frozen VGG network.
4. Extract their feature representations.
5. Calculate Content Loss and Style Loss.
6. Combine both losses into a total loss.
7. Use backpropagation and an optimizer to update the generated image pixels.
8. Repeat the process until the generated image achieves the desired style and content balance.

The total loss is:

\[
L_{total}=\lambda_cL_c+\lambda_sL_s
\]

Where:

- \(L_c\) = Content Loss.
- \(L_s\) = Style Loss.
- \(\lambda_c\) = Content weight.
- \(\lambda_s\) = Style weight.

**Important:** In this approach, we update the generated image pixels rather than training a separate transformation network.

![Optimization Based NST](assets/images/optimization-based-nst.jpeg)

### 5.2 Feed-Forward Per-Style NST

Feed-Forward NST improves generation speed by introducing a trainable Transformation Network.

Instead of optimizing image pixels repeatedly, we train a neural network to generate stylized images.

**Working Process:**

1. Select a fixed style image.
2. Use multiple content images for training.
3. Pass content images through a Transformation Network.
4. The network generates stylized images.
5. Pass the content, generated, and style images through a pretrained and frozen VGG network.
6. Calculate Content Loss and Style Loss.
7. Combine both losses into the total loss.
8. Backpropagate the loss and update the Transformation Network weights.

The total loss is:

\[
L_{total}=\lambda_cL_c+\lambda_sL_s
\]

**Important:** Unlike optimization-based NST, this approach updates the Transformation Network weights rather than individual image pixels.

After training, new content images can be stylized using a single forward pass through the trained network.

However, a separate Transformation Network is generally required for each trained style.

![Feed Forward Per Style NST](assets/images/feed-forward-per-style-nst.jpeg)

### 5.3 Adaptive Instance Normalization (AdaIN)

AdaIN stands for **Adaptive Instance Normalization**.

It improves upon traditional feed-forward NST by enabling flexible style transfer without requiring a separate Transformation Network for every style.

Instead of learning a separate network for each artistic style, AdaIN directly aligns the channel-wise mean and standard deviation of content features with those of style features.

#### Vision of AdaIN

AdaIN transfers the style of a reference image to a content image by aligning the channel-wise mean and variance of the content image's feature maps with those of the style image's feature maps.

This allows us to generate a new stylized image that preserves the semantic content and structure of the content image while adopting the visual style and appearance of the reference style image.

#### AdaIN Mathematical Operation

Let:

- \(f_c\) = Content image feature maps.
- \(f_s\) = Style image feature maps.
- \(\mu(f)\) = Channel-wise mean.
- \(\sigma(f)\) = Channel-wise standard deviation.

The AdaIN operation is:

\[
AdaIN(f_c,f_s)=
\sigma(f_s)\left(
\frac{f_c-\mu(f_c)}{\sigma(f_c)}
\right)+\mu(f_s)
\]

**How does it work?**

1. Normalize content features using their own channel-wise mean and standard deviation.
2. Scale the normalized content features using the style features' standard deviation.
3. Shift the result using the style features' mean.

The output is a transformed feature representation that retains content structure while adopting style statistics.

#### AdaIN Architecture and Loss Calculation

The following illustration represents the complete AdaIN workflow, including:

- Content and style image inputs.
- Pretrained VGG encoder.
- AdaIN transformation layer.
- Trainable decoder.
- Content and style loss calculations.
- Total loss and training objective.

![AdaIN Architecture](assets/images/adain-architecture.png)

#### AdaIN Loss Functions

Unlike traditional NST, AdaIN uses feature-statistics-based style loss.

**Content Loss**

Let:

- \(T\) = AdaIN-transformed target features.
- \(f_g\) = Features extracted from the generated image.

The content loss is:

\[
L_c=\|f_g-T\|_2^2
\]

It encourages the generated image to reconstruct the AdaIN-transformed feature representation.

**Style Loss**

The style loss matches the channel-wise mean and standard deviation of generated features with those of the reference style features.

\[
L_s=\sum_l
\left[
\|\mu(f_g^l)-\mu(f_s^l)\|_2^2
+
\|\sigma(f_g^l)-\sigma(f_s^l)\|_2^2
\right]
\]

Here:

- \(f_g^l\) = Generated image features at layer \(l\).
- \(f_s^l\) = Style image features at layer \(l\).
- \(\mu\) = Channel-wise mean.
- \(\sigma\) = Channel-wise standard deviation.

**Total Loss**

\[
L_{total}=\lambda_cL_c+\lambda_sL_s
\]

The decoder is trained to reconstruct images whose features satisfy both objectives.

---

## 6. Comparison of NST Approaches

| Feature | Optimization-Based | Feed-Forward Per-Style | AdaIN |
|---|---|---|---|
| Main optimization target | Image pixels | Network weights | Decoder weights |
| Separate network per style | No | Yes | No |
| Style flexibility | Flexible | Fixed trained style | Flexible |
| Generation speed | Slow | Fast | Fast |
| Pretrained VGG | Yes | Yes | Yes |
| Main technique | Iterative optimization | Transformation network | Feature-statistics alignment |

**Why choose AdaIN?**

AdaIN provides a practical balance between generation speed and style flexibility. It allows a single trained encoder-decoder architecture to transfer different reference styles without training a completely separate network for each style.

---

## 7. Proposed Approach — AdaIN

This project implements an AdaIN-based Neural Style Transfer pipeline.

The main idea is to separate feature extraction, feature transformation, and image reconstruction.

The pipeline consists of three major components:

**1. VGG Encoder**

A pretrained VGG network extracts high-level feature representations from content and style images.

Its parameters remain frozen during training.

**2. AdaIN Layer**

The AdaIN operation aligns the channel-wise mean and standard deviation of content features with those of style features.

**3. Trainable Decoder**

The decoder reconstructs the transformed feature representation into a stylized RGB image.

The decoder is trained using content and style losses.

---

## 8. Neural Network Architecture

### Encoder

- Uses pretrained VGG19-based feature extraction.
- Extracts hierarchical visual features.
- Remains frozen during training.
- Provides feature representations for AdaIN and loss calculations.

### AdaIN Layer

- Receives content and style feature maps.
- Calculates channel-wise mean and standard deviation.
- Normalizes content features.
- Adapts them using style statistics.

### Decoder

- Receives AdaIN-transformed feature maps.
- Uses convolution and upsampling operations.
- Reconstructs the stylized RGB image.
- Its parameters are optimized during training.

### Overall Pipeline

\[
I_c,I_s
\rightarrow VGG
\rightarrow AdaIN
\rightarrow Decoder
\rightarrow I_{generated}
\]

---

## 9. Project Structure

```text
NST/
│
├── assets/
│   ├── examples/                    # Example content, style, and generated images
│   └── images/                      # README illustrations and documentation diagrams
│       ├── nst-introduction.png
│       ├── gram-matrix.png
│       ├── content-loss.png
│       ├── optimization-based-nst.png
│       ├── feed-forward-per-style-nst.png
│       └── adain-architecture.png
│
├── experiment/
│   ├── training_model_image_outputs/ # Generated sample images during training
│   └── options.txt                  # Training configuration and experiment settings
│
├── templates/
│   └── index.html                   # Flask web application interface
│
├── trained_models/
│   ├── decoder_final.pth            # Final trained decoder weights
│   └── vgg_normalised.pth           # Pretrained normalized VGG weights
│
├── utils/
│   ├── models.py                    # VGG encoder and decoder architectures
│   └── utils.py                     # Dataset loading, image transforms, AdaIN, and feature statistics
│
├── app.py                           # Flask application and style transfer inference
├── train.py                         # Model training pipeline and loss calculations
├── requirements.txt                 # Project dependencies
├── .gitignore                       # Files and directories excluded from Git
└── README.md                        # Project documentation
```

### Important Directories

- **assets/** — Stores demonstration images and visual documentation used in the README.
- **experiment/** — Contains training-related outputs, checkpoints, and experiment configurations.
- **templates/** — Contains the HTML template rendered by the Flask application.
- **trained_models/** — Stores pretrained VGG weights and the final trained decoder.
- **utils/** — Contains reusable model architectures, dataset utilities, and AdaIN operations.

---

## 10. Technologies Used

**Programming Language**
- Python

**Deep Learning**
- PyTorch
- Torchvision

**Computer Vision**
- Pillow
- NumPy

**Web Application**
- Flask
- HTML
- CSS

**Training and Experimentation**
- Kaggle Notebooks
- NVIDIA GPU
- Matplotlib

**Version Control**
- Git
- GitHub

---

## 11. Training Strategy

The decoder is trained to progressively improve style transfer quality.

| Parameter | Value |
|---|---:|
| Epochs | 160 |
| Batch Size | 4 |
| Final Image Size | 256 × 256 |
| Content Image Size | 512 |
| Style Image Size | 512 |
| Learning Rate | 0.0001 |
| Content Weight | 1 |
| Style Weight | 5 |
| Learning Rate Decay | 0.00005 |

### Training Datasets

- **Content Dataset:** COCO-based content images.
- **Style Dataset:** Artistic style images collected from a Kaggle dataset.

The training pipeline pairs content and style images during training.

---

## 12. Installation and Execution

### Step 1 — Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Neural-Style-Transfer
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv nst_env
```

Activate the environment:

**Windows**

```bash
nst_env\Scripts\activate
```

**Linux / macOS**

```bash
source nst_env/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download Required Model Weights

Place the pretrained `vgg_normalised.pth` file inside the `trained_models/` directory.

The training and inference pipelines use these pretrained VGG weights.

### Step 5 — Run the Web Application

```bash
python app.py
```

Open the local URL displayed by Flask in your browser.

Upload a content image and a reference style image to generate a stylized result.

---

## 13. Results and Demonstration

The application allows users to upload two images:

- A content image.
- A reference style image.

The trained encoder-decoder pipeline generates a new image that combines the content structure with the visual characteristics of the selected style.

Add your final demonstration screenshots and before-and-after comparisons here.

### Example Results

| Content Image | Style Image | Stylized Output |
|---|---|---|
| Add content image | Add style image | Add generated result |

---

## 14. Deployment

The Flask application can be deployed using a cloud hosting platform that supports Python web applications.

**Live Application:** [Add Your Deployment Link Here]

---

## 15. Future Improvements

- Support higher-resolution image generation.
- Improve decoder architecture for better reconstruction quality.
- Optimize inference speed.
- Add downloadable stylized images.
- Provide adjustable style-strength control.
- Explore real-time style transfer.
- Experiment with additional pretrained feature extractors.

---

## 16. References

1. [Image Style Transfer Using Convolutional Neural Networks — Gatys et al. (2016)](https://arxiv.org/abs/1508.06576)
2. [Arbitrary Style Transfer in Real-Time with Adaptive Instance Normalization — Huang & Belongie (2017)](https://arxiv.org/abs/1703.06868)
3. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
4. [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)

---

**Built with PyTorch and a passion for Deep Learning.**