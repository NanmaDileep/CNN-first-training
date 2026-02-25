# CNN Emotion Recognition - First Training

This project contains my first implementation of a Convolutional Neural Network (CNN) for emotion recognition using grayscale facial images.

## Technologies Used
- Python
- TensorFlow
- Keras
- Matplotlib

## Dataset
This project uses the FER2013 dataset.

The dataset should be structured as:
train/
test/

Each folder must contain subfolders for the 7 emotion classes.

## Model Architecture
- Conv2D (32 filters) + MaxPooling
- Conv2D (64 filters) + MaxPooling
- Fully Connected Dense Layer (128)
- Dropout (0.5)
- Output Layer (7 classes, Softmax)

## Output
- Trained model saved as: emotion_model.h5
- Training and validation accuracy plot displayed

## Description
This model performs the initial training phase of a CNN for facial emotion classification.
