# 🧠 CIFAR-10 Vision Lab
### Deep Learning • CNN Architecture • Transfer Learning

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=38BDF8&center=true&vCenter=true&width=700&lines=Building+Intelligent+Vision+Systems;CNN+From+Scratch;Data+Augmentation+%7C+MobileNetV2;Exploring+Deep+Learning+Step+by+Step" alt="Typing SVG" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.15.1-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white" />
  <img src="https://img.shields.io/badge/Dataset-CIFAR--10-16A34A?style=for-the-badge" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Project-Deep%20Learning-7C3AED?style=flat-square" />
  <img src="https://img.shields.io/badge/Task-Image%20Classification-0891B2?style=flat-square" />
  <img src="https://img.shields.io/badge/Status-Completed-success?style=flat-square" />
</p>

---

## ✨ About The Project

**CIFAR-10 Vision Lab** is an end-to-end computer vision project focused on building, training, and evaluating deep learning models for image classification.

This project explores how CNN architectures learn visual patterns and how data augmentation and transfer learning can improve image classification workflows.

Rather than using only a pretrained model, this project explores multiple approaches — from a CNN built from scratch to MobileNetV2 feature extraction and fine-tuning.

<p align="center">
  <b>Understand → Build → Train → Compare → Evaluate</b>
</p>

---

## 🎯 Project Highlights

<table>
<tr>
<td width="50%">

### 🧠 CNN From Scratch
- LeNet-5 exploration
- Custom CNN architecture
- Convolution and pooling
- Model training and validation

</td>
<td width="50%">

### 🔄 Data Augmentation
- ImageDataGenerator
- Random image transformations
- Keras augmentation layers
- Performance comparison

</td>
</tr>
<tr>
<td width="50%">

### 🚀 Transfer Learning
- MobileNetV2
- Feature extraction
- Fine-tuning
- Training history comparison

</td>
<td width="50%">

### 📊 Model Evaluation
- Confusion matrix
- Misclassified samples
- Accuracy and loss curves
- Six-model comparison

</td>
</tr>
</table>

---

## 📦 Dataset — CIFAR-10

The CIFAR-10 dataset contains 60,000 RGB images across 10 object categories.

<p align="center">
  <img src="https://www.tensorflow.org/images/cifar10.png" width="75%" alt="CIFAR-10 sample images" />
</p>

| Dataset Property | Details |
|---|---:|
| Total Images | 60,000 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Image Resolution | 32 × 32 |
| Channels | 3 (RGB) |
| Classes | 10 |

**Classes:** Airplane · Automobile · Bird · Cat · Deer · Dog · Frog · Horse · Ship · Truck

Dataset source: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

---

## ⚙️ Deep Learning Workflow

```text
CIFAR-10 Dataset
       │
       ▼
Data Loading & Preprocessing
       │
       ▼
Exploratory Data Visualization
       │
       ▼
CNN Architecture Development
       │
       ▼
CNN Training & Evaluation
       │
       ▼
Data Augmentation Experiments
       │
       ▼
Keras Augmentation Layers
       │
       ▼
MobileNetV2 Feature Extraction
       │
       ▼
MobileNetV2 Fine-Tuning
       │
       ▼
Model Comparison & Evaluation
       │
       ▼
Visualizations & Final Results
```

---

## 🏗️ Models Implemented

| No. | Model | Experiment |
|---:|---|---|
| 01 | LeNet-5 | Classic CNN architecture |
| 02 | Custom CNN | Training without augmentation |
| 03 | CNN + ImageDataGenerator | Image augmentation |
| 04 | CNN + Keras Layers | Built-in augmentation |
| 05 | MobileNetV2 | Feature extraction |
| 06 | MobileNetV2 | Fine-tuning |

---

## 📊 Performance & Results

Six model configurations are evaluated and compared using test accuracy and loss.

> Actual numerical results are available in the project notebook. No performance values are assumed or fabricated here.

| Evaluation | Included |
|---|---|
| Training Accuracy | ✅ |
| Validation Accuracy | ✅ |
| Training Loss | ✅ |
| Validation Loss | ✅ |
| Test Accuracy | ✅ |
| Confusion Matrix | ✅ |
| Model Comparison | ✅ |

---

## 🖼️ Visual Gallery

All project visualizations are organized in the `plots/` directory.

<details>
<summary><b>📈 01 — Training & Validation Curves</b></summary>

![Training Curves](plots/training_curves.png)

</details>

<details>
<summary><b>🎯 02 — Confusion Matrix</b></summary>

![Confusion Matrix](plots/confusion_matrix.png)

</details>

<details>
<summary><b>🔍 03 — Misclassified Images</b></summary>

![Misclassified Images](plots/misclassified_images.png)

</details>

<details>
<summary><b>🔄 04 — Data Augmentation Visualization</b></summary>

![Augmentation Visualization](plots/augmentation_visualization.png)

</details>

<details>
<summary><b>📊 05 — Augmentation Performance Comparison</b></summary>

![Augmentation Comparison](plots/augmentation_comparison.png)

</details>

<details>
<summary><b>🚀 06 — MobileNetV2 Fine-Tuning History</b></summary>

![MobileNetV2 Fine-Tuning](plots/mobilenetv2_finetuning_history.png)

</details>

---

## 🛠️ Technology Stack

<p align="center">
  <img src="https://skillicons.dev/icons?i=python,tensorflow,github,vscode" alt="Technology icons" />
</p>

| Area | Technologies |
|---|---|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Numerical Computing | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Evaluation | Scikit-learn |
| Notebook | Jupyter Notebook |
| IDE | VS Code |
| Version Control | Git, GitHub |

---

## 📂 Repository Structure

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

*Notebook and HTML filenames should match the actual uploaded filenames.*

---

## 💻 Installation & Usage

**1. Clone the repository**

```bash
git clone https://github.com/dhorajiyamisri/cifar10-cnn-image-classification.git
```

**2. Navigate to the project**

```bash
cd cifar10-cnn-image-classification
```

**3. Create a virtual environment**

```bash
python -m venv .venv
```

**4. Activate the environment (Windows)**

```bash
.venv\Scripts\activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

**6. Launch Jupyter Notebook**

```bash
jupyter notebook
```

Open the notebook and run the cells.

---

## 🧩 Additional Implementation

### Residual Connection Block

A residual block was implemented to explore shortcut connections and element-wise addition in CNN architectures.

- Shortcut connection
- Two convolutional layers
- Element-wise addition
- ReLU activation

### Learning Focus

- CNN feature extraction
- Image augmentation
- Transfer learning
- Fine-tuning
- Model evaluation
- Residual learning

---

## 🔮 Future Scope

- Experiment with ResNet and EfficientNet.
- Apply hyperparameter optimization.
- Improve model generalization.
- Deploy an interactive image classification application.
- Explore real-time image prediction.

---

## 👩‍💻 About The Author

<p align="center">
  <b>Misari Dhorajiya</b><br/>
  Data Science & AI/ML Learner
</p>

<p align="center">
  <a href="https://github.com/dhorajiyamisri">
    <img src="https://img.shields.io/badge/GitHub-Profile-181717?style=for-the-badge&logo=github" />
  </a>
</p>

<p align="center">
  <i>Learning by building. Improving through experimentation.</i>
</p>

---

<p align="center">
  ⭐ If this project interests you, consider starring the repository!
</p>

<p align="center">
  <sub>Built with Python, TensorFlow & curiosity for Deep Learning.</sub>
</p>
