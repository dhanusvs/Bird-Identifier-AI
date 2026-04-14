# 🦜 BirdSense AI: 25-Species Avian Identifier

BirdSense AI is a high-performance deep learning application designed to identify 25 common bird species found in India, with a specific focus on the Kerala context. Built with **PyTorch** and optimized for **Apple Silicon (M4 Pro)**, the system provides real-time identification, bilingual descriptions (English & Malayalam), and conservation data.

## 🚀 Key Features
* **High Accuracy:** Custom-trained **MobileNetV3-Large** model achieving **93.08% validation accuracy**.
* **Model Robustness:** Integrated "Unknown" class and confidence thresholding (45%) to prevent misidentification of non-bird objects.
* **Bilingual Interface:** Full support for **English** and **Malayalam** descriptions and UI labels.
* **Scientific Metadata:** Provides Scientific Names and **IUCN Red List** conservation status for every species.
* **Multimedia Integration:** Includes high-quality reference galleries and audio files of bird calls for user verification.
* **Hardware Optimized:** Utilizes **Metal Performance Shaders (MPS)** for GPU-accelerated inference on Mac.

## 📊 Supported Species
The model identifies 25 species, including:
* **Vulnerable (VU):** Sarus Crane.
* **Near Threatened (NT):** Northern Lapwing.
* **Least Concern (LC):** Asian Green Bee-Eater, Common Kingfisher, Indian Peafowl, etc.

## 🛠️ Project Structure
```text
Bird_identifier/
├── app.py              # Streamlit Web Interface
├── app_gradio.py       # Gradio Research Interface
├── train.py            # Training script optimized for MPS
├── assets/audio/       # Bird call recordings (.mp3)
├── data/               # Augmented dataset (37,500 images)
│   ├── train/
│   └── validation/
├── models/             # Trained weights (.pth) and class labels
└── birds_metadata.json # Bilingual descriptions and scientific data