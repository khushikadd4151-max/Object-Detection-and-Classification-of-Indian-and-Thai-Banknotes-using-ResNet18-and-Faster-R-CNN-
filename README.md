# Object-Detection-and-Classification-of-Indian-and-Thai-Banknotes-using-ResNet18-and-Faster-R-CNN-

REPORT
Title: Object Detection and Classification of Indian and Thai Banknotes using ResNet18 & Faster R-CNN Course: Image Processing for Societal Applications DS556
Submitted By: Khushi Kadd (2024DSS1009) Mandeep Singh (2024DSS1010)
1. Introduction
Currency recognition is an essential task in financial systems, vending machines, ATMs, and counterfeit detection mechanisms. Banknotes, with their intricate designs, varying colors, and multiple denominations, pose a unique challenge for computer vision models. Furthermore, Indian and Thai banknotes have both new and old versions, making classification harder.
The objective of this project is twofold:
1. Classification of banknotes into their correct denomination using a fine-tuned ResNet18 model.
2. Object Detection of banknotes in natural images using Faster R-CNN, enabling localization and recognition simultaneously.
By combining these tasks, we aim to build a robust deep learning system capable of detecting and classifying banknotes from two different countries, covering 15 denominations in total.
2. Dataset Description
We used the Indian_Thai_BankNotes_Dataset dataset, containing 3000 images of Indian and Thai banknotes, distributed equally across 15 denominations:
● Indian Banknotes (10 denominations):
○ INDIA10OLD, INDIA10NEW, INDIA20, INDIA50OLD, INDIA50NEW,
○ INDIA100OLD, INDIA100NEW, INDIA200, INDIA500, INDIA2000
● Thai Banknotes (5 denominations):
○ THAI20, THAI50, THAI100, THAI500, THAI1000
Key characteristics:
● 200 images per denomination.
● Images stored in structured directories for training, validation, and testing.
● Realistic variations in lighting, orientation, and scale.
Dataset split (stratified):
● Training set: 1800 images (60%)
● Validation set: 600 images (20%)
● Test set: 600 images (20%)
This ensured balanced representation across all classes in each split.
3. Methodology
3.1 Data Preprocessing
● Transformations:
○ Resize images to 224×224 (ResNet input size).
○ Data augmentation: random horizontal flips, rotations, normalization.
● Dataset class: Implemented custom PyTorch Dataset to handle labels and image loading.
● DataLoader: Batch size of 32, shuffling for training.
3.2 Classification using ResNet18
● Model Selection: ResNet18 was chosen because it is lightweight yet powerful, pre-trained on ImageNet, and well-suited for transfer learning.
Architecture Modifications: model.fc = nn.Linear(model.fc.in_features, 15)
●
● Loss Function: CrossEntropyLoss
● Optimizer: Adam optimizer, learning rate tuned to 1e-4
● Training Setup:
○ Device: CUDA (GPU)
○ Epochs: 10
○ Checkpoint saving for best validation accuracy
3.3 Object Detection using Faster R-CNN
● Model Selection: Faster R-CNN with ResNet50 backbone (pre-trained on COCO).
● Why Faster R-CNN?
○ Provides a balance between accuracy and inference time.
○ Uses Region Proposal Networks (RPNs) to identify candidate object regions.
● Model Modifications:
○ Final head modified for banknote detection (single "banknote" object class + background).
● Loss Function: Combination of classification loss (cross-entropy) and regression loss (smooth L1) for bounding boxes.
● Optimizer: SGD with momentum (0.9), LR = 0.005
● Training: 20 epochs on GPU.
4. Results
4.1 Classification (ResNet18)
● Validation Accuracy (final): 98.17%
● Test Accuracy: 98.50%
Classification Report (Test Set):
● F1-scores above 0.95 for all 15 denominations.
● Only minor misclassifications between visually similar notes:
○ THAI500 vs THAI50
○ INDIA500 vs INDIA2000
Confusion Matrix:
● Nearly perfect diagonal dominance.
● Indicates strong ability of ResNet18 to generalize across all denominations.
Training Dynamics:
● Training loss reduced steadily from 0.80 → 0.05.
● Validation accuracy stabilized above 95% from epoch 3 onward, peaking at ~98%.
4.2 Object Detection (Faster R-CNN)
● Mean Average Precision (mAP @0.5): ~92%
● Precision: 90%+
● Recall: ~91%
Observations:
● Model was highly effective in localizing single/multiple notes in an image.
● Bounding boxes were tight and aligned with note edges.
● Errors mainly occurred in:
○ Images with occluded or partially visible notes.
○ Background colors similar to banknotes (causing false positives).
5. Visualization
Classification
● Randomly selected test images were classified with high confidence.
● Example outputs:
○ “INDIA100NEW” → 99.8% confidence
○ “THAI50” → 98.2% confidence
Object Detection
● Example images with multiple banknotes were annotated with bounding boxes.
● Each bounding box was correctly localized and classified as “banknote”.
● Demonstrates robustness for real-world scenarios.
6. Conclusion
This project successfully demonstrated the application of deep learning for banknote detection and classification:
● ResNet18 provided excellent classification accuracy (98.5%) across 15 denominations.
● Faster R-CNN reliably detected banknotes in varied environments, achieving ~92% mAP.
The combined pipeline ensures:
1. Detection of notes in cluttered/real-world images.
2. Classification of detected notes into the correct denomination.
This system can serve as a prototype for automated teller machines (ATMs), retail systems, or currency authentication applications.
7. Future Work
● Dataset Expansion: Include more real-world variations (folded, torn, counterfeit notes).
● Model Exploration: Test YOLOv8 or EfficientDet for real-time deployment.
● Edge Deployment: Optimize models for mobile/embedded devices.
● Multi-task Learning: Combine detection and classification in a single end-to-end framework.
