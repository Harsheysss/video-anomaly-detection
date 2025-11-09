# Driver Fatigue & Discomfort Detection System
## Time Series Anomaly Detection using Computer Vision

### 🎯 Project Overview
This system detects drowsiness and discomfort in drivers using **spatiotemporal anomaly detection**. Unlike traditional frame-by-frame detection, this approach models **temporal patterns** in facial behavior to identify fatigue and distraction.

### 🔬 Technical Approach

#### **1. Feature Extraction (Computer Vision)**
- **Eye Aspect Ratio (EAR)**: Detects eye closure patterns
- **Mouth Aspect Ratio (MAR)**: Identifies yawning behavior
- **Head Pose Estimation**: Tracks pitch, yaw, roll for distraction detection
- Uses **MediaPipe Face Mesh** for robust facial landmark detection

#### **2. Temporal Modeling (Time Series)**
- Converts visual features into **time series sequences**
- **LSTM Autoencoder** learns normal attentive driving patterns
- Detects anomalies based on **reconstruction error**
- Sequence length: 30 frames (~1 second at 30fps)

#### **3. Detection Methods**
1. **Rule-based**: Fast, threshold-based detection
   - EAR < 0.25 for 15 frames → Drowsiness
   - MAR > 0.6 → Yawning
   - Head angle deviation → Distraction

2. **ML-based**: LSTM Autoencoder for temporal anomaly detection
   - Trained on normal driving behavior
   - Flags unusual temporal patterns
   - More robust to individual variations

### 📊 Features Tracked
| Feature | Normal Range | Anomaly Indicator |
|---------|--------------|-------------------|
| Eye Aspect Ratio (EAR) | 0.25 - 0.35 | < 0.25 (closed eyes) |
| Mouth Aspect Ratio (MAR) | 0.3 - 0.5 | > 0.6 (yawning) |
| Head Pitch | -10° to 10° | > 20° (looking down/up) |
| Head Yaw | -15° to 15° | > 30° (turned away) |
| Head Roll | -10° to 10° | > 20° (tilted head) |

### 🚀 Quick Start

#### Installation
```bash
# Install PyTorch with CUDA support (for GPU acceleration)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install other dependencies
pip install -r requirements.txt
```

**Note:** PyTorch with CUDA 12.1 support is installed for GPU acceleration. If you don't have an NVIDIA GPU, PyTorch will automatically fall back to CPU.

#### Run the System
```bash
python maincode.py
```

### 📋 Usage Modes

#### **Mode 1: Simple Real-time Detection**
- No training required
- Uses threshold-based rules
- Immediate feedback
- Good for testing setup

#### **Mode 2: Collect Training Data**
- Record 5-10 minutes of normal driving
- Maintain alert, attentive posture
- Data saved as `.npy` file
- Required for ML-based detection

#### **Mode 3: Train ML Model**
- Builds LSTM Autoencoder
- Trains on your normal behavior patterns
- Saves model for later use
- Recommended: 50+ epochs

#### **Mode 4: ML-based Detection**
- Uses trained LSTM model
- More accurate temporal anomaly detection
- Personalized to your baseline behavior
- Lower false positive rate

#### **Mode 5: Video File Analysis**
- Test on pre-recorded videos
- Useful for debugging and demos
- Supports common video formats

### 🏗️ Architecture

```
Input: Video Frame
    ↓
[MediaPipe Face Mesh]
    ↓
Facial Landmarks (468 points)
    ↓
[Feature Extraction]
    ↓
EAR, MAR, Pitch, Yaw, Roll
    ↓
[Time Series Buffer] (30 frames)
    ↓
┌─────────────────────┬──────────────────────┐
│  Rule-based         │   LSTM Autoencoder   │
│  Threshold Check    │   (PyTorch + CUDA)   │
└─────────────────────┴──────────────────────┘
    ↓                           ↓
Simple Alerts          Anomaly Score
    ↓                           ↓
[Combined Alert System]
    ↓
Visual Feedback + Warnings
```

### 🧠 LSTM Autoencoder Architecture (PyTorch)

```
Input: (30, 5) - 30 timesteps, 5 features
    ↓
[LSTM Layer] 64 hidden units
    ↓
[LSTM Layer] 32 hidden units (bottleneck)
    ↓
[Repeat Encoded State] 30 times
    ↓
[LSTM Layer] 32 hidden units
    ↓
[LSTM Layer] 64 hidden units
    ↓
[Linear Layer] 5 outputs
    ↓
Reconstructed Sequence: (30, 5)

Loss: MSE Loss
Optimizer: Adam (lr=0.001)
Device: CUDA (GPU) if available, else CPU
Anomaly: MSE > threshold
```

### 📈 Why This is Better Than Basic CCTV Detection

✅ **Temporal Understanding**: Models behavior over time, not just snapshots  
✅ **Personalized**: Adapts to individual baseline patterns  
✅ **Multi-modal**: Combines eye, mouth, and head pose information  
✅ **Explainable**: Visual feedback shows which features triggered alerts  
✅ **Real-world Application**: Directly applicable to fleet safety, autonomous vehicles  
✅ **Research-grade**: Uses state-of-the-art deep learning techniques  

### 🎓 Key Differentiators

| Generic CCTV Detection | This Project |
|------------------------|--------------|
| Frame-by-frame analysis | **Time series sequences** |
| Simple motion detection | **Behavioral pattern learning** |
| High false positives | **LSTM-based temporal filtering** |
| No personalization | **Individual baseline modeling** |
| Binary alerts | **Gradual anomaly scoring** |

### 📊 Expected Results

- **Detection Accuracy**: 85-95% (with proper training)
- **False Positive Rate**: <5% (ML-based)
- **Real-time Performance**: 30 fps on modern CPU, 60+ fps on GPU
- **Alert Latency**: ~1 second (sequence buffer time)
- **GPU Acceleration**: Up to 10x faster training with CUDA

### 🔧 Customization

Adjust thresholds in `DriverMonitoringSystem` class:
```python
self.EAR_THRESHOLD = 0.25      # Eye closure
self.MAR_THRESHOLD = 0.6       # Yawning
self.CONSECUTIVE_FRAMES = 15   # Alert delay
```

Modify sequence length:
```python
system = DriverMonitoringSystem(sequence_length=60)  # 2 seconds at 30fps
```

### 📦 Datasets for Enhancement

- **NTHU Drowsy Driver Detection Dataset**
- **YawDD (Yawning Detection Dataset)**
- **UTDrive**
- **EyeBlink8**

### 🎯 Future Enhancements

- [ ] Add voice alerts
- [ ] Multi-person detection (taxi/uber scenarios)
- [ ] Integration with vehicle CAN bus
- [ ] Cloud-based analytics dashboard
- [ ] Mobile app integration
- [ ] Fatigue scoring over trip duration

### 📝 Project Report Structure

1. **Introduction**: Driver safety statistics, motivation
2. **Literature Review**: Existing drowsiness detection methods
3. **Methodology**: 
   - Feature extraction techniques
   - LSTM Autoencoder architecture
   - Training procedure
4. **Implementation**: System design, code structure
5. **Results**: Accuracy metrics, visualization
6. **Discussion**: Limitations, real-world applicability
7. **Conclusion**: Impact and future work

### 🏆 What Makes This Stand Out

✨ **Novel Application**: Time series anomaly detection in driver monitoring  
✨ **Deep Learning**: LSTM Autoencoder for temporal modeling  
✨ **GPU Accelerated**: PyTorch with CUDA support for fast training and inference  
✨ **Practical**: Real-time implementation with visual feedback  
✨ **Scalable**: Can be deployed in vehicles, fleet management  
✨ **Explainable**: Clear feature visualization and alert reasoning  
✨ **Modern Stack**: PyTorch instead of older TensorFlow implementations  

### 📞 Controls

- **'q'**: Quit application
- **'s'**: Save current frame
- **ESC**: Stop training data collection

---

**Built for**: Computer Vision Time Series Anomaly Detection Project  
**Focus**: Driver Fatigue & Discomfort Detection  
**Approach**: Spatiotemporal Behavioral Analysis
