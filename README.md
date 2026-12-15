# 🧠 CIFAR-10 Image Classification using Deep Learning

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge\&logo=python\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/TensorFlow-2.15.1-orange?style=for-the-badge&logo=tensorflow&logoColor=white](https://img.shields.io/badge/TensorFlow-2.15.1-orange?style=for-the-badge\&logo=tensorflow\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Keras-Deep%20Learning-red?style=for-the-badge&logo=keras&logoColor=white](https://img.shields.io/badge/Keras-Deep%20Learning-red?style=for-the-badge\&logo=keras\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Dataset-CIFAR--10-green?style=for-the-badge](https://img.shields.io/badge/Dataset-CIFAR--10-green?style=for-the-badge)" />
&#x20; \<img src="[https://img.shields.io/badge/Status-Completed-success?style=for-the-badge](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)" />
\</p>

\<p align="center">
&#x20; \*\*An end-to-end deep learning project exploring CNN architectures, image augmentation, and transfer learning for multi-class image classification.\*\*
\</p>

---

## 📌 Project Overview

This project focuses on building and evaluating deep learning models for image classification using the **CIFAR-10 dataset**.

It explores the complete workflow of an image classification system, starting from data preprocessing and visualization to CNN model development, data augmentation, transfer learning, fine-tuning, and model evaluation.

The objective is to understand how different deep learning techniques affect classification performance and generalization.

## 🎯 Project Objectives

- Understand image data preprocessing and visualization.
- Build a Convolutional Neural Network (CNN) from scratch.
- Explore convolution, pooling, padding, and stride operations.
- Apply image data augmentation.
- Compare models trained with and without augmentation.
- Implement Keras augmentation layers.
- Perform transfer learning using MobileNetV2.
- Fine-tune a pretrained deep learning model.
- Evaluate model performance using classification metrics and visualizations.
- Understand residual connections in CNN architectures.

## 📊 Dataset — CIFAR-10

The project uses the CIFAR-10 dataset, which contains 60,000 color images divided into 10 different classes.

| Dataset Details   | Information |
| ----------------- | ----------- |
| Total Images      | 60,000      |
| Training Images   | 50,000      |
| Testing Images    | 10,000      |
| Image Dimensions  | 32 × 32     |
| Color Channels    | 3 (RGB)     |
| Number of Classes | 10          |

### Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

The dataset is loaded using TensorFlow/Keras, so manual dataset downloading is not required.

## 🏗️ Models & Techniques Implemented

### 1. CNN from Scratch

- LeNet-5 architecture exploration.
- Custom CNN architecture.
- Convolutional layers.
- Max pooling.
- Flattening and Dense layers.
- Model training and validation.

### 2. Data Augmentation

- ImageDataGenerator.
- Random image transformations.
- Comparison of augmented and non-augmented training.

### 3. Keras Data Augmentation

- Augmentation using preprocessing layers.
- Training with built-in Keras augmentation techniques.

### 4. MobileNetV2 Transfer Learning

- Pretrained MobileNetV2 feature extraction.
- Fine-tuning selected layers.
- Comparison of feature extraction and fine-tuning performance.

### 5. Residual Connection

- Implementation of a residual block.
- Shortcut connection.
- Element-wise addition of feature maps.

## 📈 Model Comparison

The project evaluates six model configurations:

| Model                    | Approach               |
| ------------------------ | ---------------------- |
| LeNet-5                  | Basic CNN architecture |
| CNN from Scratch         | Without augmentation   |
| CNN + Augmentation       | ImageDataGenerator     |
| CNN + Keras Augmentation | Augmentation layers    |
| MobileNetV2              | Feature Extraction     |
| MobileNetV2              | Fine-Tuning            |

Performance is compared using test accuracy, loss, and other evaluation metrics.

*Actual model scores will be reported from the executed notebook results.*

## 📉 Visualizations

The project includes the following saved visualizations:

| Visualization              | Description                                   |
| -------------------------- | --------------------------------------------- |
| Training Curves            | Training and validation accuracy/loss         |
| Confusion Matrix           | Classification performance across 10 classes  |
| Misclassified Images       | Examples of incorrect predictions             |
| Augmentation Visualization | Original and transformed images               |
| Augmentation Comparison    | CNN performance with and without augmentation |
| MobileNetV2 Fine-Tuning    | Feature extraction vs fine-tuning history     |

All generated plots are available in the `plots/` directory.

## 🛠️ Technology Stack

| Category                   | Tools                     |
| -------------------------- | ------------------------- |
| Programming Language       | Python                    |
| Deep Learning              | TensorFlow, Keras         |
| Numerical Computing        | NumPy, Pandas             |
| Visualization              | Matplotlib, Seaborn       |
| Machine Learning Utilities | Scikit-learn              |
| Development Environment    | Jupyter Notebook, VS Code |
| Version Control            | Git, GitHub               |

## 📁 Project Structure

```text
cifar10-cnn-image-classification/
│
├── plots/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── misclassified_images.png
│   ├── augmentation_visualization.png
│   ├── augmentation_comparison.png
│   └── mobilenetv2_finetuning_history.png
│
├── Project_A_CNN_From_Scratch.ipynb
├── Project_A_CNN_From_Scratch.html
├── requirements.txt
└── README.md
```

*The notebook and HTML filenames above are examples; use your actual uploaded filenames.*

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/dhorajiyamisri/cifar10-cnn-image-classification.git
```

### 2. Navigate to the project folder

```bash
cd cifar10-cnn-image-classification
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the notebook

```bash
jupyter notebook
```

Open the project notebook and execute its cells.

## 🔍 Model Evaluation

The project uses multiple evaluation methods:

- Training and validation accuracy.
- Training and validation loss.
- Test accuracy and test loss.
- Confusion matrix.
- Misclassified image analysis.
- Comparative model performance.

These evaluations help understand model learning, generalization, and classification errors.

## 💡 Key Learnings

- Understanding CNN architecture and feature extraction.
- Learning how convolutional layers process images.
- Comparing data augmentation strategies.
- Understanding transfer learning and fine-tuning.
- Evaluating multiple deep learning architectures.
- Implementing residual connections.
- Building a complete image classification workflow.

## 🚀 Future Improvements

- Experiment with deeper CNN architectures.
- Explore ResNet and EfficientNet.
- Apply hyperparameter tuning.
- Improve model generalization.
- Deploy the trained model using Streamlit.
- Build an interactive image prediction interface.

## 👩‍💻 Author

**Misari Dhorajiya**

Aspiring Data Scientist | AI & ML Enthusiast

- GitHub: [@dhorajiyamisri](https://github.com/dhorajiyamisri)
- LinkedIn: [Connect with me](https://www.linkedin.com/)

---

\<p align="center">   \*\*Built with Python, TensorFlow, and curiosity for Deep Learning.\*\* \</p>

\<p align="center">   ⭐ If you find this project interesting, consider giving it a star! \</p>

