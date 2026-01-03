# Intelligent Crowd Density & Risk Analyzer using CNN and OpenCV

A machine learning project that analyzes crowd images and classifies them into different density levels (Low, Medium, High) using Convolutional Neural Networks (CNN) and OpenCV for image processing.

## Project Overview

This project uses deep learning to automatically detect crowd density in images. It can be useful for crowd management and safety monitoring at public events, railway stations, malls, etc.

## Technologies Used

- Python 3.x
- TensorFlow / Keras
- OpenCV
- NumPy
- Matplotlib

## Project Structure

```
crowd_risk_project/
├── data/
│   └── train/
│       ├── low/
│       ├── medium/
│       └── high/
├── model/
├── notebooks/
├── annotate_dataset.py
├── train_crowd_model.py
├── test_image.py
├── main.py
└── README.md
```

## How to Run

### Step 1: Install Dependencies

```
pip install tensorflow opencv-python numpy matplotlib tqdm
```

### Step 2: Prepare Dataset

Place your crowd images in the source folder and run:
```
python annotate_dataset.py
```

This will automatically classify images into low, medium, and high density categories.

### Step 3: Train the Model

```
python train_crowd_model.py
```

The trained model will be saved as `crowd_density_model.h5`

### Step 4: Test on New Images

Place your test image as `test.jpg` and run:
```
python test_image.py
```

## Model Architecture

- 2 Convolutional layers with ReLU activation
- 2 MaxPooling layers
- Fully connected Dense layer (128 neurons)
- Dropout layer (0.3) for regularization
- Output layer with Softmax activation (3 classes)

## Results

The model achieves good accuracy on the validation set after training for 10 epochs.

## Requirements

- Python 3.8 or higher
- TensorFlow 2.x
- Minimum 4GB RAM recommended
