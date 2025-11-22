Object Detection and Classification of Indian and Thai Banknotes using Resnet18 & Faster R-CNN

This repository contains two machine learning projects based on image data of Indian and Thai banknotes:

Banknote Classification (ResNet18)

Banknote Object Detection (Faster R-CNN)

The projects demonstrate how to use deep learning with PyTorch and pre-trained models to classify and detect banknotes in images.

1. Libraries Used
General-purpose

os, glob, zipfile — for working with files and directories.

pandas, numpy — to handle structured data and arrays.

matplotlib, seaborn — for visualization of results, confusion matrices, and sample outputs.

scikit-learn (sklearn) — for splitting datasets and evaluation metrics such as accuracy, precision, recall, and F1 score.

Deep Learning

torch (PyTorch) — the core deep learning framework for training and inference.

torch.nn — building neural network layers and loss functions.

torch.optim — optimizers like Adam and SGD for training.

torchvision — pre-trained models (ResNet, Faster R-CNN), image transforms, and object detection utilities.

pycocotools (optional) — used for standardized evaluation metrics in object detection.

2. Project 1: Banknote Classification
Objective

Classify banknote images into one of 15 denominations (both Indian and Thai notes). Each image belongs to exactly one class.

Workflow

Dataset Loading

The dataset is organized into folders by denomination.

Each image is paired with a label (e.g., INR_50, THB_100).

Exploration

Count total images.

Count images per denomination to check class balance.

Splitting Data

Images are split into training, validation, and test sets.

Stratified splitting ensures each set has proportional samples from all denominations.

Transforms & Augmentation

Training images are augmented with random flips, rotations, and crops to improve generalization.

Validation and test images are resized and normalized.

Model Setup

A pre-trained ResNet18 model is used as the base.

Its last fully connected layer is replaced to output 15 classes.

Training

The model learns by minimizing cross-entropy loss between predictions and true labels.

An optimizer (Adam or SGD) updates weights.

Training is monitored on validation data to prevent overfitting.

Evaluation

On the test set, predictions are compared to true labels.

Metrics: Accuracy, precision, recall, F1-score.

A confusion matrix shows where the model confuses denominations.

Visualization

Sample predictions on test images.

Confusion matrix heatmap.

Training vs validation loss/accuracy curves.

3. Project 2: Banknote Detection (Faster R-CNN)
Objective

Detect and localize banknotes in images by drawing bounding boxes and assigning each box a denomination label.

Workflow

Dataset Loading

Each image has corresponding annotations (bounding boxes and labels).

Bounding boxes are in the format [xmin, ymin, xmax, ymax].

Custom Dataset Class

Each dataset item returns:

The image tensor.

A target dictionary containing:

boxes: coordinates of all banknotes in the image.

labels: class indices of each banknote.

Transforms

Images are converted to tensors and normalized.

Augmentations (e.g., random flips) are applied consistently to both images and bounding boxes.

DataLoader

A special collate_fn is used because different images may have different numbers of objects.

The DataLoader groups images and their target dicts into batches.

Model Setup

A pre-trained Faster R-CNN with ResNet50-FPN backbone is used.

The classifier head is modified for the number of banknote classes.

Training

In training mode, the model outputs several losses:

loss_classifier — classification of regions.

loss_box_reg — bounding box regression loss.

loss_objectness — object vs background.

loss_rpn_box_reg — region proposal adjustments.

Total loss is minimized with SGD or Adam.

Evaluation

In evaluation mode, the model outputs predictions:

Bounding boxes.

Class labels.

Confidence scores.

Predictions are filtered using a confidence threshold (e.g., 0.5).

Metrics such as mAP (mean Average Precision) can be calculated.

Visualization

Bounding boxes are drawn on sample images with predicted labels and confidence scores.

Results show the model’s ability to detect multiple notes in one image.

4. Key Differences Between Classification & Detection

Classification: One label per image, model predicts the denomination.

Detection: Multiple labels and bounding boxes per image, model predicts both location and denomination.

Loss functions: Classification uses Cross-Entropy; Detection uses a combination of multiple losses.

Data format: Classification has (image, label) pairs; Detection has (image, target_dict) where target_dict contains boxes and labels.

5. Why Use Pre-trained Models?

ResNet18 (classification) and Faster R-CNN (detection) are pretrained on ImageNet/COCO.

Pretrained models already know general features (edges, textures, shapes).

Fine-tuning adapts them to recognize specific features of Indian and Thai banknotes.

This drastically reduces training time and improves performance.

6. Summary

Classification Project: Focused on recognizing the correct denomination of a single banknote image.

Detection Project: Focused on locating and labeling multiple banknotes in complex images.

Both projects demonstrate practical applications of deep learning for currency recognition using PyTorch.

