# 🦜 BirdSense AI  
**Cross-Platform Bird Identification App (Flutter + TFLite)**

BirdSense AI is a mobile application that identifies **25 bird species commonly found in India**, with region-specific metadata focused on **Kerala**.  

Originally developed using **PyTorch**, the model has been optimized and deployed on mobile using **TensorFlow Lite**, enabling real-time inference directly on-device.

---

# 🚀 Features

- 🌐 **Bilingual Support** (English & Malayalam)  
- ⚡ **Real-Time On-Device Inference** (TensorFlow Lite)  
- 🔊 **Bird Call Playback**  
- 📊 **Confidence Scoring with 45% threshold**  
- 🧬 **Scientific Information (IUCN status)**  

---

# 🧠 Model Overview

- Architecture: **MobileNetV3-Large**  
- Training Framework: **PyTorch**  
- Validation Accuracy: **93.08%**  
- Deployment Format: **TensorFlow Lite (.tflite)**  
- Input Size: `224 × 224`  

---

# 📂 Project Structure

```
bird_sense_app/
│
├── assets/
│   ├── bird_model.tflite
│   ├── labels.txt
│   ├── birds_metadata.json
│   └── audio/
│
├── lib/
│   ├── main.dart
│   └── services/
│       ├── bird_classifier.dart
│       └── metadata_service.dart
│
└── pubspec.yaml
```

---

# 📱 Installation

## Run Locally

```
git clone https://github.com/dhanusvs/Bird-Identifier-AI.git
cd Bird-Identifier-AI/bird_sense_app
flutter pub get
flutter run
```

---

## Build APK

```
flutter build apk --release
```

---

# ⚙️ Dependencies

- `tflite_flutter`  
- `image`  
- `image_picker`  
- `audioplayers`  

---

# 🔮 Future Improvements

- Bird sound recognition  
- Cloud model updates  
- Location-based suggestions  
- More species support  

---

# 👨‍💻 Author



---

# 📄 License


