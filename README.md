# Heritage-Image-Classifier
# Heritage Image Classifier

An AI-powered image classification module for identifying and validating heritage monuments and historical landmarks from images.

This module uses **MediaPipe Image Classifier** to analyze an input image, generate classification scores, and determine whether the detected visual content is relevant to the target heritage categories.

##  Features

* Image-based heritage classification
* MediaPipe Image Classifier integration
* Confidence-score based filtering
* Configurable classification threshold
* Supports local images and image-processing pipelines
* Returns structured classification results
* Designed to integrate with larger AI/media pipelines

##  How It Works

The classifier follows this basic pipeline:

```text
Input Image
     ↓
Image Preprocessing
     ↓
MediaPipe Image Classifier
     ↓
Classification Results
     ↓
Confidence Threshold
     ↓
Accepted / Rejected Result
```

The classifier evaluates the image and compares the prediction confidence against a predefined threshold.

### Confidence Threshold

The current threshold is:

```text
0.28
```

A prediction is considered relevant when its confidence score meets or exceeds this threshold.

The threshold can be adjusted depending on the quality of the model and the requirements of the application.

## 🛠️ Tech Stack

* Python
* MediaPipe
* MediaPipe Tasks
* Image Classification
* Machine Learning
* Computer Vision

##  Suggested Project Structure

```text
heritage-image-classifier/
│
├── heritage_image_classifier.py
├── model/
│   └── classifier.tflite
├── images/
│   └── sample.jpg
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/heritage-image-classifier.git
cd heritage-image-classifier
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

##  Requirements

Example `requirements.txt`:

```text
mediapipe
pillow
```

Additional dependencies can be added depending on the rest of the image-processing pipeline.

##  Usage

Import the classifier into your Python application:

```python
from heritage_image_classifier import classify_image
```

Then provide the path to the image:

```python
result = classify_image("images/sample.jpg")
print(result)
```

The classifier returns the prediction information along with its confidence score.

Example:

```text
Label: Heritage Monument
Confidence: 0.74
Status: Accepted
```

##  Classification Logic

The classifier uses a confidence threshold to reduce low-confidence predictions.

```python
THRESHOLD = 0.28
```

Conceptually:

```python
if confidence >= THRESHOLD:
    accept_prediction()
else:
    reject_prediction()
```

This allows the module to balance **recall and precision** depending on the application's requirements.

##  Example

For an image of a historical monument:

```text
Input
  ↓
MediaPipe Image Classifier
  ↓
Heritage Monument: 0.74
  ↓
0.74 >= 0.28
  ↓
Prediction Accepted
```

For an unrelated image:

```text
Input
  ↓
MediaPipe Image Classifier
  ↓
Heritage Monument: 0.12
  ↓
0.12 < 0.28
  ↓
Prediction Rejected
```

##  Integration

This module can be used as an individual component inside a larger media-processing pipeline.

For example:

```text
Image Collection
       ↓
Image Download / Upload
       ↓
Image Preprocessing
       ↓
Heritage Image Classifier
       ↓
Confidence Filtering
       ↓
Relevant Images
       ↓
Metadata / Caption / Content Pipeline
```

This makes the classifier useful as an early-stage filtering component before sending images to more computationally expensive AI models.

##  Future Improvements

* Add multiple heritage categories
* Support batch image classification
* Add image quality detection
* Improve threshold calibration using validation data
* Add model confidence visualization
* Support GPU acceleration where available
* Add automated evaluation metrics
* Integrate with the complete Katha AI media pipeline

##  Author

**Mayank**

This module is part of an AI-powered media processing and heritage-content pipeline.
