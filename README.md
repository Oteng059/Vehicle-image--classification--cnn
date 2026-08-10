# Vehicle Image Classification Using a Convolutional Neural Network

## Project Overview

This project applies a Convolutional Neural Network (CNN) to the classification of vehicle images into 20 different vehicle categories.

The project was developed using Python and PyTorch, with Google Colab providing GPU acceleration (Tesla T4) during model training.

**Author:** Oteng Abigail Kyeraa  
**Index Number:** UEB3503323
**Course:** Artificial Intelligence (Machine Learning Project)

---

## Dataset

The dataset contains **3,698** vehicle images belonging to **20 classes**:

- Airplane  
- Ambulance  
- Bicycle  
- Boat  
- Bus  
- Car  
- Fire Truck  
- Helicopter  
- Hovercraft  
- Jet Ski  
- Kayak  
- Motorcycle  
- Rickshaw  
- Scooter  
- Segway  
- Skateboard  
- Tractor  
- Truck  
- Unicycle  
- Van  

### Dataset Split

| Subset       | Images |
|--------------|--------|
| Training     | 2,588  |
| Validation   | 555    |
| Test         | 555    |
| **Total**    | **3,698** |

The split was performed in a stratified manner to preserve class proportions across all subsets.

---

## Methodology

### Preprocessing

Images were resized and cropped to **224 × 224** pixels.

**Training transformations** (with data augmentation):

- Resize → Random Crop → Random Horizontal Flip → Random Rotation (±10°) → ToTensor

**Validation / Test transformations** (deterministic):

- Resize → Center Crop → ToTensor

A custom PyTorch `Dataset` and `DataLoader` were implemented to load the images in batches of 32.

### CNN Architecture

The model is a custom CNN consisting of three convolutional blocks followed by a fully connected classifier:

```mermaid
flowchart TD
    A[Input<br/>3 × 224 × 224] --> B[Conv2D<br/>3 → 32<br/>ReLU]
    B --> C[MaxPool]
    C --> D[Conv2D<br/>32 → 64<br/>ReLU]
    D --> E[MaxPool]
    E --> F[Conv2D<br/>64 → 128<br/>ReLU]
    F --> G[MaxPool]
    G --> H[Flatten]
    H --> I[Fully Connected<br/>100352 → 256<br/>ReLU]
    I --> J[Fully Connected<br/>256 → 20]
    J --> K[Class Prediction]
```

### Training Configuration

| Setting            | Value              |
|--------------------|--------------------|
| Loss function      | Cross-Entropy Loss |
| Optimiser          | Adam               |
| Learning rate      | 0.001              |
| Batch size         | 32                 |
| Epochs             | 20                 |
| Hardware           | Tesla T4 (CUDA)    |

---

## Results

After 20 training epochs:

| Metric                    | Result     |
|---------------------------|------------|
| Training Accuracy         | 56.30%     |
| Validation Accuracy       | 42.70%     |
| **Test Accuracy**         | **43.60%** |
| Macro F1-score            | 0.4323     |
| Weighted F1-score         | 0.4318     |

The model achieved a test accuracy of **43.60%** on 555 previously unseen test images.

Training accuracy increased from 6.61% (epoch 1) to 56.30% (epoch 20), while validation accuracy increased from 10.81% to 42.70%. This demonstrates that the network successfully learned useful visual features.

A training–validation gap of 13.60 percentage points indicates moderate overfitting.

---

## Error Analysis

The most frequent misclassifications were:

1. Skateboard → Kayak — 7 images  
2. Car → Van — 6 images  
3. Truck → Van — 5 images  
4. Truck → Tractor — 5 images  
5. Bus → Van — 5 images  
6. Boat → Jet Ski — 5 images  
7. Unicycle → Segway — 4 images  
8. Scooter → Segway — 4 images  
9. Rickshaw → Tractor — 4 images  
10. Motorcycle → Helicopter — 4 images  

These errors show that the model had difficulty distinguishing several visually similar vehicle categories.

---

## Limitations

- The model is a relatively simple CNN trained from scratch.
- Computational resources were limited to the Google Colab free tier (Tesla T4). Training for 20 epochs already required more than one hour, which restricted further architectural experimentation.
- A moderate degree of overfitting was observed (training accuracy 56.30% vs validation accuracy 42.70%).
- The trained model weights were saved only to the temporary Colab runtime and were lost when the session ended. All evaluation results remain fully documented in the notebook.

---

## Future Improvements

Possible improvements include:

- Using a deeper CNN architecture
- Adding Batch Normalization and Dropout
- Using adaptive / global average pooling
- Applying learning-rate scheduling
- Training for more epochs when more computational resources are available
- Using **transfer learning** with pretrained architectures such as ResNet-18
- Performing additional hyperparameter tuning

---

## Project Structure

```text
vehicle-image-classification-cnn/
├── README.md
├── vehicle_classification.ipynb
├── requirements.txt
└── results/                  (optional)
    ├── accuracy_curve.png
    ├── loss_curve.png
    ├── confusion_matrix.png
    └── normalized_confusion_matrix.png
```

---

## Technologies

- Python  
- PyTorch  
- Torchvision  
- NumPy  
- Pandas  
- Scikit-learn  
- Matplotlib  
- Seaborn  
- Google Colab  
- CUDA / Tesla T4 GPU  

---

## How to Run

1. Open the notebook in Google Colab (or a local Jupyter environment with a GPU recommended).
2. Install the required packages if needed:

   ```bash
   pip install -r requirements.txt
   ```

3. Mount Google Drive (if using the original dataset location) or place the dataset in the expected path.
4. Run the cells sequentially.

**Note:** The dataset itself is not included in this repository. It must be obtained separately from the original source.
