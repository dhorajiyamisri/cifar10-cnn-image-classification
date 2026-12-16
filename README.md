# 🧠 CIFAR-10 Image Classification using CNN

## 📄 Problem Statement

Image classification is one of the important applications of Deep Learning and Computer Vision.

The objective of this project is to build a Convolutional Neural Network (CNN) to classify images into 10 different categories using the CIFAR-10 dataset.

The project explores CNN architecture, convolution operations, pooling, image preprocessing, model training, data augmentation, transfer learning, fine-tuning, and residual connections.

The main objective is to understand how different CNN approaches perform on image classification and compare their test accuracy.

## 📂 Project Files

| File / Folder | Description |
|---|---|
| `DL_PR4A.ipynb` | Complete project implementation |
| `plots/` | Saved training and evaluation visualizations |
| `training_curves.png` | Training and validation accuracy/loss |
| `confusion_matrix.png` | CIFAR-10 confusion matrix |
| `misclassified_images.png` | Incorrectly classified image samples |
| `augmentation_visualization.png` | Original and augmented images |
| `augmentation_comparison.png` | CNN performance with and without augmentation |
| `mobilenetv2_finetuning_history.png` | MobileNetV2 feature extraction and fine-tuning curves |

## 🛠 Tools Used

- Python
- TensorFlow
- Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## 🎬 Project Demo

GitHub Repository: [CIFAR-10 CNN Image Classification](https://github.com/dhorajiyamisri/cifar10-cnn-image-classification)

## 🧬 Step 1: Dataset Loading & Exploration

### 1.1 Load & Understand Dataset

The CIFAR-10 dataset was loaded using the Keras built-in dataset loader.

```python
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()

print("Training Images:", X_train.shape)
print("Testing Images:", X_test.shape)
```

**Dataset Information:**

| Dataset | Shape |
|---|---|
| Training Images | (50000, 32, 32, 3) |
| Testing Images | (10000, 32, 32, 3) |
| Training Labels | (50000, 1) |
| Testing Labels | (10000, 1) |

The dataset contains 10 classes: Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, and Truck.

🎯 **Insight:** CIFAR-10 contains 60,000 colour images of size 32×32 pixels, divided into 50,000 training images and 10,000 testing images.

### 1.2 Visualize CIFAR-10 Classes

Visualized five sample images from each of the 10 classes using a 5×10 grid.

🎯 **Insight:** Some classes, such as Cat and Dog or Automobile and Truck, have visually similar features, making classification challenging.

### 1.3 Pixel Distribution & Normalization

Pixel values were examined before and after normalization.

```python
X_train = X_train.astype('float32') / 255.0
X_test = X_test.astype('float32') / 255.0
```

🎯 **Insight:** Normalization converts pixel values from the range 0–255 to 0–1, helping neural networks train more effectively.

### 1.4 One-Hot Encoding

Converted integer class labels into one-hot encoded vectors.

```python
y_train_ohe = keras.utils.to_categorical(y_train, 10)
y_test_ohe = keras.utils.to_categorical(y_test, 10)
```

🎯 **Insight:** One-hot encoding represents each of the 10 classes as a vector, which works with the Softmax output layer and categorical crossentropy loss.

## 🔧 Step 2: Understanding CNN Operations

### 2.1 Manual Convolution

Performed convolution manually on a grayscale CIFAR-10 image using a 3×3 edge detection kernel.

🎯 **Insight:** Convolution applies a filter over image regions to extract important features such as edges and patterns.

### 2.2 Padding: VALID vs SAME

Implemented and visualized both VALID and SAME padding.

- VALID padding reduces the output dimensions.
- SAME padding maintains the spatial dimensions when used with stride 1.

🎯 **Insight:** Padding controls the spatial size of feature maps and helps preserve information near image boundaries.

### 2.3 Effect of Strides

Compared convolution output dimensions using different stride values.

🎯 **Insight:** A larger stride moves the filter farther at each step, reducing the output dimensions and computational requirements.

### 2.4 Build and Visualise Feature Maps

Created a convolution layer with 16 filters and visualized the resulting feature maps.

🎯 **Insight:** Different filters learn different visual patterns, helping CNNs identify useful image features.

## 🧠 Step 3: CNN Architecture & Implementation

### 3.1 MaxPooling vs AveragePooling

Compared MaxPooling and AveragePooling operations using feature maps.

🎯 **Insight:** MaxPooling retains the strongest activation, while AveragePooling calculates the average value in each region. Both reduce spatial dimensions.

### 3.2 Flatten Layer

Implemented the Flatten layer to convert 3D feature maps into a one-dimensional vector.

🎯 **Insight:** Flatten connects convolutional feature extraction layers with fully connected Dense layers.

### 3.3 LeNet-5 Architecture

Implemented the LeNet-5 architecture adapted for CIFAR-10 classification.

Architecture:

`Input → Conv2D → AveragePooling → Conv2D → AveragePooling → Flatten → Dense → Dense → Softmax`

🎯 **Insight:** LeNet-5 demonstrates the basic CNN structure using convolution, pooling, and fully connected layers.

### 3.4 Custom CNN Baseline

Built a custom CNN architecture using multiple convolutional and pooling layers.

```python
custom_cnn = keras.Sequential([
    keras.layers.Input(shape=(32, 32, 3)),
    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    keras.layers.MaxPooling2D((2, 2)),
    keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    keras.layers.GlobalAveragePooling2D(),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dense(10, activation='softmax')
])
```

**Model Parameters:**

- Total Parameters: 175,018
- Trainable Parameters: 175,018

🎯 **Insight:** The custom CNN extracts increasingly complex image features while keeping the total parameter count below 2 million.

## 🏋️ Step 4: Model Training & Evaluation

### 4.1 Backpropagation in CNN

Studied the forward pass, loss calculation, and backpropagation process used to update CNN weights.

🎯 **Insight:** Backpropagation calculates gradients of the loss and updates the model weights to improve predictions.

### 4.2 Compile and Train the CNN

Compiled and trained the custom CNN using:

- Optimizer: Adam
- Loss: Categorical Crossentropy
- Metric: Accuracy
- Epochs: 10
- Batch Size: 128
- Validation Split: 0.1
- EarlyStopping
- ReduceLROnPlateau

🎯 **Insight:** The custom CNN achieved 71.76% training accuracy and 71.90% validation accuracy after 10 epochs.

### 4.3 Plot Training Curves

Visualized training and validation accuracy and loss.

🎯 **Insight:** Training curves help understand model learning behaviour and identify possible overfitting or underfitting.

## 🔄 Step 5: Data Augmentation

### 5.1 Why Data Augmentation?

Data augmentation increases training image variety through random transformations.

🎯 **Insight:** Augmentation helps a model learn from different variations of images instead of memorizing only the original training samples.

### 5.2 ImageDataGenerator

Applied the following transformations:

- Rotation
- Width and height shifting
- Horizontal flipping
- Zoom
- Nearest fill mode

```python
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)
```

🎯 **Insight:** ImageDataGenerator creates modified training images dynamically using random transformations.

### 5.3 Keras Preprocessing Layers

Implemented augmentation inside the CNN using:

- RandomFlip
- RandomRotation
- RandomZoom
- RandomTranslation

🎯 **Insight:** Keras augmentation layers integrate image transformations directly into the model architecture.

### 5.4 Augmentation Results

Compared the test accuracy of the three CNN approaches.

| Model | Test Accuracy |
|---|---:|
| Original CNN | 70.35% |
| ImageDataGenerator CNN | 39.87% |
| Keras Augmentation CNN | 58.51% |

🎯 **Insight:** In this run, the original CNN achieved higher test accuracy than the two augmentation models. The ImageDataGenerator training was interrupted after its first epoch due to an input-data warning, so its result should be interpreted accordingly.

## 🚀 Step 6: MobileNetV2 Transfer Learning

### 6.1 Why Transfer Learning?

Transfer learning reuses features learned by a model trained on a large dataset such as ImageNet.

🎯 **Insight:** Pre-trained models can provide useful image features without training an entire deep network from scratch.

### 6.2 Feature Extraction with MobileNetV2

Loaded MobileNetV2 with ImageNet weights and resized CIFAR-10 images from 32×32 to 96×96 pixels.

```python
base_model = keras.applications.MobileNetV2(
    input_shape=(96, 96, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False
```

Added a classification head using GlobalAveragePooling2D, Dense, and Softmax layers.

🎯 **Insight:** Feature extraction keeps the pre-trained MobileNetV2 layers frozen and trains only the newly added classification head.

### 6.3 Feature Extraction Results

- Test Loss: 0.4821
- Test Accuracy: 85.58%

🎯 **Insight:** MobileNetV2 feature extraction achieved higher test accuracy than the custom CNN baseline in this project.

### 6.4 Fine-Tuning

Unfroze the MobileNetV2 base model and enabled training for the last 30 layers.

Used a lower learning rate of 0.00001 to make controlled updates to the pre-trained weights.

🎯 **Insight:** Fine-tuning adapts selected pre-trained layers to the target dataset while preserving useful features learned from ImageNet.

### 6.5 Fine-Tuning Results

- Trainable Layers: 30
- Non-Trainable Layers: 124
- Test Loss: 0.4505
- Test Accuracy: 87.55%

🎯 **Insight:** Fine-tuning improved the MobileNetV2 test accuracy from 85.58% to 87.55%.

## 🧩 Step 7: Residual Connection

Implemented a residual block using the Keras Functional API.

The architecture contains:

- Main convolution path
- Shortcut connection
- Add layer
- ReLU activation

🎯 **Insight:** Residual connections allow input information to bypass convolutional layers and combine with their output, supporting better gradient flow in deeper networks.

## 📈 Step 8: Model Comparison

Compared the independently evaluated models using their recorded test accuracy.

| Model | Test Accuracy |
|---|---:|
| Custom CNN (Without Augmentation) | 70.35% |
| CNN + ImageDataGenerator | 39.87% |
| CNN + Keras Augmentation | 58.51% |
| MobileNetV2 Feature Extraction | 85.58% |
| MobileNetV2 Fine-Tuning | **87.55%** |

🎯 **Insight:** MobileNetV2 Fine-Tuning achieved the highest verified test accuracy of 87.55% among the models evaluated in this project.

## 💡 Step 9: Observations & Key Findings

1. CIFAR-10 contains 10 image classes and requires the model to learn visual patterns.
2. Normalization scales image pixels to a suitable range for training.
3. CNN layers extract spatial features using convolution and pooling.
4. Data augmentation introduces image variations, but its effectiveness depends on training configuration.
5. MobileNetV2 transfer learning achieved better test accuracy than the custom CNN.
6. Fine-tuning improved the MobileNetV2 test accuracy to 87.55%.
7. Residual connections demonstrate how shortcut paths can be used in deeper neural network architectures.

## 📂 Project Workflow

1. Load and explore the CIFAR-10 dataset.
2. Normalize images and encode class labels.
3. Understand convolution, padding, strides, and pooling.
4. Implement LeNet-5 and a custom CNN.
5. Train and evaluate the custom CNN.
6. Apply ImageDataGenerator and Keras augmentation layers.
7. Implement MobileNetV2 feature extraction.
8. Fine-tune selected MobileNetV2 layers.
9. Implement a residual connection.
10. Compare model performance and visualize results.

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dhorajiyamisri/cifar10-cnn-image-classification.git
```

### 2. Navigate to Project Folder

```bash
cd cifar10-cnn-image-classification
```

### 3. Install Required Libraries

```bash
pip install tensorflow==2.15.1 numpy matplotlib seaborn scikit-learn jupyter
```

### 4. Run Jupyter Notebook

```bash
jupyter notebook
```

Open `DL_PR4A.ipynb` and run the notebook cells.

## ✅ Next Steps

- Further improve CNN generalization.
- Experiment with additional CNN architectures.
- Explore different augmentation configurations.
- Improve class-wise classification performance.

## 🙏 Thank You!

Thank you for exploring this CIFAR-10 Image Classification project.

This project helped demonstrate CNN fundamentals, image preprocessing, data augmentation, transfer learning, fine-tuning, and residual connections using TensorFlow and Keras.

**Made with ❤️ using Python & Deep Learning.**
