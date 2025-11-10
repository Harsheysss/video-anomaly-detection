"""
Driver Fatigue & Discomfort Detection System
Time Series Anomaly Detection using Computer Vision

This system detects drowsiness and discomfort in drivers by:
1. Extracting facial landmarks (eyes, mouth, head pose)
2. Computing time-series features (EAR, MAR, head tilt)
3. Using LSTM Autoencoder to detect temporal anomalies
4. Providing real-time alerts
"""

import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import distance
from collections import deque
import time
import matplotlib.pyplot as plt
from datetime import datetime
import json
import os

# Try to import deep learning libraries (optional for basic mode)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    DEEP_LEARNING_AVAILABLE = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch available. Using device: {DEVICE}")
    if torch.cuda.is_available():
        print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
except ImportError:
    DEEP_LEARNING_AVAILABLE = False
    DEVICE = "cpu"
    print("PyTorch not available. Running in basic detection mode.")


class FacialFeatureExtractor:
    """Extract facial features for drowsiness detection"""
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Landmark indices for eyes and mouth
        self.LEFT_EYE = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE = [33, 160, 158, 133, 153, 144]
        # Better mouth landmarks: [left, right, top, bottom, inner_top, inner_bottom]
        # Using outer lip landmarks for better yawn detection
        self.MOUTH_OUTER = [61, 291, 0, 17, 269, 405, 39, 181]
        
    def eye_aspect_ratio(self, eye_landmarks):
        """Calculate Eye Aspect Ratio (EAR)"""
        # Vertical distances
        A = distance.euclidean(eye_landmarks[1], eye_landmarks[5])
        B = distance.euclidean(eye_landmarks[2], eye_landmarks[4])
        # Horizontal distance
        C = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
        
        # EAR formula
        ear = (A + B) / (2.0 * C)
        return ear
    
    def mouth_aspect_ratio(self, mouth_landmarks):
        """Calculate Mouth Aspect Ratio (MAR) for yawn detection"""
        # Using more reliable vertical and horizontal distances
        # mouth_landmarks: [61, 291, 0, 17, 269, 405, 39, 181]
        
        # Top lip to bottom lip (vertical distances)
        A = distance.euclidean(mouth_landmarks[2], mouth_landmarks[3])  # 0 to 17
        B = distance.euclidean(mouth_landmarks[4], mouth_landmarks[5])  # 269 to 405
        C = distance.euclidean(mouth_landmarks[6], mouth_landmarks[7])  # 39 to 181
        
        # Left to right (horizontal distance)
        D = distance.euclidean(mouth_landmarks[0], mouth_landmarks[1])  # 61 to 291
        
        # MAR formula: average vertical / horizontal
        mar = (A + B + C) / (3.0 * D)
        return mar
    
    def head_pose_angles(self, landmarks, frame_width, frame_height):
        """Calculate head pose (pitch, yaw, roll) for distraction detection"""
        # 3D model points
        model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left Mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ])
        
        # 2D image points (from landmarks)
        image_points = np.array([
            landmarks[1],    # Nose tip
            landmarks[152],  # Chin
            landmarks[263],  # Left eye left corner
            landmarks[33],   # Right eye right corner
            landmarks[287],  # Left mouth corner
            landmarks[57]    # Right mouth corner
        ], dtype="double")
        
        # Camera internals
        focal_length = frame_width
        center = (frame_width / 2, frame_height / 2)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype="double"
        )
        
        dist_coeffs = np.zeros((4, 1))
        
        # Solve PnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        
        # Calculate Euler angles
        pose_mat = cv2.hconcat((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(pose_mat)
        
        pitch, yaw, roll = euler_angles.flatten()[:3]
        
        return pitch, yaw, roll
    
    def extract_features(self, frame):
        """Extract all features from a frame"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        landmarks = results.multi_face_landmarks[0].landmark
        h, w = frame.shape[:2]
        
        # Convert landmarks to pixel coordinates
        landmarks_px = []
        for lm in landmarks:
            landmarks_px.append([lm.x * w, lm.y * h])
        landmarks_px = np.array(landmarks_px)
        
        # Extract eye landmarks
        left_eye = [landmarks_px[i] for i in self.LEFT_EYE]
        right_eye = [landmarks_px[i] for i in self.RIGHT_EYE]
        
        # Calculate EAR for both eyes
        left_ear = self.eye_aspect_ratio(left_eye)
        right_ear = self.eye_aspect_ratio(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0
        
        # Extract mouth landmarks and calculate MAR
        mouth = [landmarks_px[i] for i in self.MOUTH_OUTER]
        mar = self.mouth_aspect_ratio(mouth)
        
        # Calculate head pose
        pitch, yaw, roll = self.head_pose_angles(landmarks_px, w, h)
        
        features = {
            'ear': avg_ear,
            'mar': mar,
            'pitch': pitch,
            'yaw': yaw,
            'roll': roll,
            'landmarks': landmarks_px
        }
        
        return features


class LSTMAutoencoderModel(nn.Module):
    """PyTorch LSTM Autoencoder model"""
    
    def __init__(self, n_features=5, hidden_size_1=64, hidden_size_2=32):
        super(LSTMAutoencoderModel, self).__init__()
        self.n_features = n_features
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        
        # Encoder
        self.encoder_lstm1 = nn.LSTM(n_features, hidden_size_1, batch_first=True)
        self.encoder_lstm2 = nn.LSTM(hidden_size_1, hidden_size_2, batch_first=True)
        
        # Decoder
        self.decoder_lstm1 = nn.LSTM(hidden_size_2, hidden_size_2, batch_first=True)
        self.decoder_lstm2 = nn.LSTM(hidden_size_2, hidden_size_1, batch_first=True)
        self.output_layer = nn.Linear(hidden_size_1, n_features)
        
    def forward(self, x):
        # Encoder
        x, (hidden1, cell1) = self.encoder_lstm1(x)
        x, (hidden2, cell2) = self.encoder_lstm2(x)
        
        # Use the last hidden state
        encoded = hidden2
        
        # Decoder - repeat the encoded state for each time step
        batch_size = x.size(0)
        sequence_length = x.size(1)
        
        # Repeat encoded state for all timesteps
        decoder_input = encoded.repeat(sequence_length, 1, 1).permute(1, 0, 2)
        
        x, _ = self.decoder_lstm1(decoder_input)
        x, _ = self.decoder_lstm2(x)
        x = self.output_layer(x)
        
        return x


class LSTMAutoencoder:
    """LSTM-based Autoencoder for temporal anomaly detection (PyTorch)"""
    
    def __init__(self, sequence_length=30, n_features=5):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        self.threshold = None
        self.device = DEVICE if DEEP_LEARNING_AVAILABLE else "cpu"
        
    def build_model(self):
        """Build LSTM Autoencoder architecture"""
        if not DEEP_LEARNING_AVAILABLE:
            print("PyTorch not available. Cannot build LSTM model.")
            return
        
        self.model = LSTMAutoencoderModel(n_features=self.n_features).to(self.device)
        print(f"Model built and moved to {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        return self.model
    
    def train(self, normal_sequences, epochs=50, batch_size=32, validation_split=0.2):
        """Train on normal driving behavior sequences"""
        if not DEEP_LEARNING_AVAILABLE or self.model is None:
            print("Model not available for training.")
            return
        
        # Convert to PyTorch tensors
        data_tensor = torch.FloatTensor(normal_sequences).to(self.device)
        
        # Split into train and validation
        val_size = int(len(data_tensor) * validation_split)
        train_size = len(data_tensor) - val_size
        
        train_data = data_tensor[:train_size]
        val_data = data_tensor[train_size:]
        
        # Create data loaders
        train_dataset = TensorDataset(train_data, train_data)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        val_dataset = TensorDataset(val_data, val_data)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Setup optimizer and loss
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        
        # Training loop
        train_losses = []
        val_losses = []
        
        print(f"\nTraining on {self.device}...")
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
            
            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        
        # Calculate threshold based on reconstruction error
        self.model.eval()
        with torch.no_grad():
            predictions = self.model(data_tensor)
            mse = torch.mean((data_tensor - predictions) ** 2, dim=(1, 2)).cpu().numpy()
        
        self.threshold = np.mean(mse) + 2 * np.std(mse)
        
        print(f"\nTraining complete. Anomaly threshold: {self.threshold:.4f}")
        
        return {'train_loss': train_losses, 'val_loss': val_losses}
    
    def detect_anomaly(self, sequence):
        """Detect if a sequence is anomalous"""
        if not DEEP_LEARNING_AVAILABLE or self.model is None:
            return False, 0.0
        
        self.model.eval()
        with torch.no_grad():
            sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
            reconstruction = self.model(sequence_tensor)
            mse = torch.mean((sequence_tensor - reconstruction) ** 2).item()
        
        is_anomaly = mse > self.threshold if self.threshold else False
        return is_anomaly, mse
    
    def save_model(self, filepath='driver_fatigue_model.pth'):
        """Save trained model"""
        if self.model and DEEP_LEARNING_AVAILABLE:
            checkpoint = {
                'model_state_dict': self.model.state_dict(),
                'threshold': self.threshold,
                'n_features': self.n_features,
                'sequence_length': self.sequence_length
            }
            torch.save(checkpoint, filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='driver_fatigue_model.pth'):
        """Load trained model"""
        if DEEP_LEARNING_AVAILABLE:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            # Build model if not already built
            if self.model is None:
                self.build_model()
            
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.threshold = checkpoint['threshold']
            self.model.eval()
            
            print(f"Model loaded from {filepath}")
            print(f"Threshold: {self.threshold:.4f}")


class DriverMonitoringSystem:
    """Main system for real-time driver monitoring"""
    
    def __init__(self, sequence_length=30, use_ml=True):
        self.feature_extractor = FacialFeatureExtractor()
        self.sequence_length = sequence_length
        self.use_ml = use_ml and DEEP_LEARNING_AVAILABLE
        
        # Feature buffers (time series)
        self.feature_buffer = deque(maxlen=sequence_length)
        
        # Simple threshold-based detection parameters
        self.EAR_THRESHOLD = 0.25
        self.MAR_THRESHOLD = 0.65  # Adjusted for new MAR calculation method
        self.CONSECUTIVE_FRAMES = 15
        self.YAWN_CONSECUTIVE_FRAMES = 20  # Need sustained yawning to trigger alert
        
        self.drowsy_frames = 0
        self.yawn_frames = 0
        
        # MAR smoothing buffer to reduce noise
        self.mar_history = deque(maxlen=5)
        self.max_mar_seen = 0.0  # Track maximum MAR for calibration reference
        
        # ML-based detection
        if self.use_ml:
            self.autoencoder = LSTMAutoencoder(sequence_length=sequence_length)
        else:
            self.autoencoder = None
        
        # Statistics
        self.anomaly_count = 0
        self.frame_count = 0
        
    def simple_detection(self, features):
        """Simple rule-based drowsiness detection"""
        alerts = []
        
        # Eye closure detection
        if features['ear'] < self.EAR_THRESHOLD:
            self.drowsy_frames += 1
        else:
            self.drowsy_frames = 0
        
        if self.drowsy_frames >= self.CONSECUTIVE_FRAMES:
            alerts.append("DROWSINESS DETECTED!")
        
        # Yawn detection with smoothing - need sustained high MAR to avoid false positives
        # Add current MAR to history buffer
        self.mar_history.append(features['mar'])
        
        # Calculate smoothed MAR (average of last 5 frames)
        smoothed_mar = np.mean(list(self.mar_history)) if len(self.mar_history) > 0 else features['mar']
        
        # Track maximum MAR for user reference
        if features['mar'] > self.max_mar_seen:
            self.max_mar_seen = features['mar']
        
        # Only trigger if SMOOTHED MAR exceeds threshold
        if smoothed_mar > self.MAR_THRESHOLD:
            self.yawn_frames += 1
        else:
            self.yawn_frames = max(0, self.yawn_frames - 3)  # Decrease even faster
        
        if self.yawn_frames >= self.YAWN_CONSECUTIVE_FRAMES:
            alerts.append("YAWNING DETECTED!")
        
        # Head pose - checking for distraction
        if abs(features['yaw']) > 30:
            alerts.append("HEAD TURNED AWAY!")
        
        if abs(features['pitch']) > 20:
            alerts.append("LOOKING DOWN/UP!")
        
        return alerts
    
    def ml_detection(self, features):
        """ML-based anomaly detection"""
        # Add features to buffer
        feature_vector = [
            features['ear'],
            features['mar'],
            features['pitch'] / 90.0,  # Normalize
            features['yaw'] / 90.0,
            features['roll'] / 90.0
        ]
        self.feature_buffer.append(feature_vector)
        
        # Need full sequence
        if len(self.feature_buffer) < self.sequence_length:
            return False, 0.0
        
        # Create sequence
        sequence = np.array(self.feature_buffer)
        
        # Detect anomaly
        is_anomaly, score = self.autoencoder.detect_anomaly(sequence)
        
        if is_anomaly:
            self.anomaly_count += 1
        
        return is_anomaly, score
    
    def draw_features(self, frame, features, alerts, ml_score=None):
        """Draw features and alerts on frame"""
        h, w = frame.shape[:2]
        
        # Draw facial landmarks
        if features['landmarks'] is not None:
            for point in features['landmarks']:
                cv2.circle(frame, (int(point[0]), int(point[1])), 1, (0, 255, 0), -1)
        
        # Draw feature values
        y_offset = 30
        cv2.putText(frame, f"EAR: {features['ear']:.3f}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 30
        # Color code MAR based on threshold
        mar_color = (0, 0, 255) if features['mar'] > self.MAR_THRESHOLD else (255, 255, 255)
        cv2.putText(frame, f"MAR: {features['mar']:.3f} (Threshold: {self.MAR_THRESHOLD})", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, mar_color, 2)
        
        y_offset += 30
        cv2.putText(frame, f"MAR Max Seen: {self.max_mar_seen:.3f}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Yawn Counter: {self.yawn_frames}/{self.YAWN_CONSECUTIVE_FRAMES}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Pitch: {features['pitch']:.1f}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        y_offset += 30
        cv2.putText(frame, f"Yaw: {features['yaw']:.1f}", (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        if ml_score is not None:
            y_offset += 30
            cv2.putText(frame, f"Anomaly Score: {ml_score:.4f}", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw alerts
        if alerts:
            y_alert = h - 100
            for alert in alerts:
                cv2.rectangle(frame, (0, y_alert - 35), (w, y_alert + 5), (0, 0, 255), -1)
                cv2.putText(frame, alert, (10, y_alert),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                y_alert += 50
        
        return frame
    
    def run_real_time(self, camera_id=0):
        """Run real-time driver monitoring"""
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("Error: Could not open camera")
            return
        
        print("Driver Monitoring System Active")
        print("Press 'q' to quit")
        print("Press 's' to save current frame")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            
            # Extract features
            features = self.feature_extractor.extract_features(frame)
            
            if features is None:
                cv2.putText(frame, "No face detected", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow('Driver Monitoring', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            
            # Detect anomalies
            alerts = self.simple_detection(features)
            ml_score = None
            
            if self.use_ml and self.autoencoder.model:
                is_anomaly, ml_score = self.ml_detection(features)
                if is_anomaly:
                    alerts.append("ML: ANOMALY DETECTED!")
            
            # Draw on frame
            frame = self.draw_features(frame, features, alerts, ml_score)
            
            # Show frame
            cv2.imshow('Driver Monitoring', frame)
            
            # Handle key press
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(filename, frame)
                print(f"Saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print statistics
        print(f"\nSession Statistics:")
        print(f"Total frames: {self.frame_count}")
        print(f"Anomalies detected: {self.anomaly_count}")


def collect_training_data(duration_minutes=5, output_file='normal_driving_data.npy'):
    """Collect normal driving data for training"""
    print(f"Collecting {duration_minutes} minutes of NORMAL driving behavior...")
    print("Please maintain alert, attentive posture during recording.")
    print("Press 'q' to stop early")
    
    system = DriverMonitoringSystem(use_ml=False)
    cap = cv2.VideoCapture(0)
    
    collected_sequences = []
    feature_buffer = deque(maxlen=30)
    
    start_time = time.time()
    end_time = start_time + (duration_minutes * 60)
    
    while time.time() < end_time:
        ret, frame = cap.read()
        if not ret:
            break
        
        features = system.feature_extractor.extract_features(frame)
        
        if features:
            feature_vector = [
                features['ear'],
                features['mar'],
                features['pitch'] / 90.0,
                features['yaw'] / 90.0,
                features['roll'] / 90.0
            ]
            feature_buffer.append(feature_vector)
            
            if len(feature_buffer) == 30:
                collected_sequences.append(np.array(feature_buffer))
            
            # Show progress
            remaining = int(end_time - time.time())
            cv2.putText(frame, f"Recording: {remaining}s remaining", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Sequences: {len(collected_sequences)}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Data Collection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Save data
    if collected_sequences:
        data = np.array(collected_sequences)
        np.save(output_file, data)
        print(f"\nCollected {len(collected_sequences)} sequences")
        print(f"Saved to: {output_file}")
        return data
    else:
        print("No data collected!")
        return None


def main():
    """Main function with menu"""
    print("=" * 60)
    print("Driver Fatigue & Discomfort Detection System")
    print("Time Series Anomaly Detection")
    print("=" * 60)
    print("\nOptions:")
    print("1. Run real-time monitoring (Simple threshold-based)")
    print("2. Collect training data (normal driving)")
    print("3. Train ML model")
    print("4. Run real-time monitoring (ML-based)")
    print("5. Test with video file")
    
    choice = input("\nEnter choice (1-5): ")
    
    if choice == '1':
        print("\nStarting simple detection mode...")
        system = DriverMonitoringSystem(use_ml=False)
        system.run_real_time()
    
    elif choice == '2':
        duration = int(input("Enter recording duration in minutes (recommended: 5-10): "))
        collect_training_data(duration_minutes=duration)
    
    elif choice == '3':
        if not DEEP_LEARNING_AVAILABLE:
            print("PyTorch not installed. Please install: pip install torch torchvision")
            return
        
        data_file = input("Enter training data file (default: normal_driving_data.npy): ") or "normal_driving_data.npy"
        
        if not os.path.exists(data_file):
            print(f"File {data_file} not found. Please collect data first (option 2)")
            return
        
        print("Loading training data...")
        data = np.load(data_file)
        print(f"Loaded {len(data)} sequences")
        
        print("Building model...")
        autoencoder = LSTMAutoencoder()
        autoencoder.build_model()
        
        print("Training model...")
        epochs = int(input("Enter number of epochs (default: 50): ") or "50")
        autoencoder.train(data, epochs=epochs)
        
        print("Saving model...")
        autoencoder.save_model()
        print("Model saved as 'driver_fatigue_model.pth'")
    
    elif choice == '4':
        if not DEEP_LEARNING_AVAILABLE:
            print("PyTorch not installed. Please install: pip install torch torchvision")
            return
        
        if not os.path.exists('driver_fatigue_model.pth'):
            print("Model not found. Please train model first (option 3)")
            return
        
        print("Loading model...")
        system = DriverMonitoringSystem(use_ml=True)
        system.autoencoder.load_model()
        
        print("Starting ML-based detection...")
        system.run_real_time()
    
    elif choice == '5':
        video_path = input("Enter video file path: ")
        if not os.path.exists(video_path):
            print("Video file not found!")
            return
        
        # Similar to run_real_time but with video file
        system = DriverMonitoringSystem(use_ml=False)
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            features = system.feature_extractor.extract_features(frame)
            if features:
                alerts = system.simple_detection(features)
                frame = system.draw_features(frame, features, alerts)
            
            cv2.imshow('Video Analysis', frame)
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
