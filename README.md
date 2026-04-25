🦜 BirdSense AI: Cross-Platform Avian Identifier
BirdSense AI is a professional-grade mobile application designed to identify 25 common bird species found in India, with specialized metadata for the Kerala region. Originally developed as a research project using PyTorch, it has been fully ported to Flutter for real-time mobile inference.
📊 Project Progression & Milestones
Phase 1: Custom training of MobileNetV3-Large in PyTorch, achieving 93.08% validation accuracy.

Phase 2: Model quantization and conversion from .pth to TensorFlow Lite (TFLite) for edge deployment.

Phase 3: Development of a bilingual Flutter UI with Softmax-normalized confidence scoring.

Phase 4: Integration of audioplayers for species-specific vocalization playback.
🚀 Key Features
Dual-Language Support: Seamless toggle between English and Malayalam for all bird descriptions and UI elements.

Real-Time Inference: Optimized TFLite pipeline for low-latency identification on Android and iOS.

Scientific Accuracy: Integrated IUCN Red List status and scientific nomenclature for every identified species.

Bimodal Verification: Users can verify AI predictions via high-fidelity audio bird calls and visual descriptions.

Smart Thresholding: Implemented a 45% confidence threshold to filter noise and prevent false positives.
Core Logic: Flutter & Dart.AI Engine: TensorFlow Lite (tflite_flutter).Image Processing: package:image (Resizing to $224 \times 224$ with ImageNet normalization).Hardware: Optimized for Apple Silicon (M4 Pro) development and Raspberry Pi 4 deployment.Deployment Optimization: * Debug Build: Standard debugging model deployed at approximately 220 MB for full logging and inspection.Release Optimization: Application size significantly reduced through AOT compilation, asset compression, and ABI splitting for production.
📂 Mobile App Structure
bird_sense_app/
├── assets/
│   ├── bird_model.tflite     # Optimized 25-class TFLite model
│   ├── labels.txt            # Class index mapping
│   ├── birds_metadata.json   # Bilingual JSON database
│   └── audio/                # .mp3 recordings of bird calls
├── lib/
│   ├── main.dart             # UI, Theme, and Audio Controller
│   └── services/
│       ├── bird_classifier.dart # Image processing & TFLite inference
│       └── metadata_service.dart # Metadata retrieval logic
└── pubspec.yaml              # Dependency and asset configuration
📈 Supported Species Highlights
The system recognizes 25 species with specific focus on conservation status:

Vulnerable (VU): Sarus Crane.

Near Threatened (NT): Northern Lapwing.

Least Concern (LC): Common Kingfisher, Indian Peacock, Asian Green Bee-Eater, etc.
📲 Deployment
