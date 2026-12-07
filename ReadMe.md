# Face Expression Classification — CNN and Flask

A Flask image-upload application that uses a saved convolutional neural network (CNN) to classify facial expressions into seven labels.

> **Important:** A facial-expression label is not reliable evidence of a person's true feelings, intentions or psychological state. This is an educational demonstration.

## Features and workflow
1. The user enters a name and email address and uploads a JPG/PNG/JPEG image.
2. Flask saves the image to `uploads/`.
3. The image is resized to 48 × 48, converted to grayscale and normalized to 0–1.
4. `face_emotionModel.h5` predicts one of seven labels.
5. The page displays the predicted expression and a short message.
6. A local SQLite database stores name, email, image path and predicted class.

**Labels:** `angry`, `disgust`, `fear`, `happy`, `sad`, `surprise`, `neutral`.

## CNN architecture
The training script `model.py` defines two convolution/max-pooling blocks (32 and 64 filters), a dense layer of 128 neurons, dropout of 0.3 and a softmax output. It uses TensorFlow/Keras, an 80/20 training/validation split, 48 × 48 grayscale inputs, Adam, categorical cross-entropy and up to 20 epochs. The best model is checkpointed based on validation accuracy.

Training images are expected in class folders under `data/`, which are excluded from the repository. No independent numerical accuracy result is verified here.

## Run locally

```bash
git clone https://github.com/Dayomikun1/FACE-EMOTION-DETECTOR.git
cd FACE-EMOTION-DETECTOR
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r Requirements.txt
python app.py
```

Visit `http://127.0.0.1:5000/`. The saved model must exist at the project root.

## Key files
- `app.py` — Flask upload, inference and SQLite logging
- `model.py` — CNN training script
- `face_emotionModel.h5` — saved trained model
- `templates/index.html` — upload form
- `Requirements.txt` — dependencies
- `.gitignore` — ignores uploads, database and training data

## Privacy, security and limitations
**The current app collects personal information and saves uploaded images locally.** Do not accept real public submissions without informed consent, retention/deletion controls, stronger file validation, access controls and privacy protections. Flask debug mode is enabled in the current source and should be disabled in production. The app neither detects nor crops faces; it classifies the supplied image directly. Check that class index order matches training-folder order. Predictions may be affected by image quality, demographics, pose and lighting. Do not use outputs for surveillance, hiring, medical or other consequential decisions.
