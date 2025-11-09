"""
GPU Benchmark - Compare CPU vs GPU performance
"""

import torch
import torch.nn as nn
import time
import numpy as np

print("=" * 70)
print("GPU vs CPU Performance Benchmark")
print("Driver Fatigue Detection - LSTM Autoencoder")
print("=" * 70)

# Check CUDA
if not torch.cuda.is_available():
    print("\n⚠️ CUDA not available. Only CPU benchmark will run.")
    DEVICES = ['cpu']
else:
    print(f"\n✓ GPU: {torch.cuda.get_device_name(0)}")
    DEVICES = ['cpu', 'cuda']

# Define the LSTM Autoencoder model
class LSTMAutoencoderModel(nn.Module):
    def __init__(self, n_features=5, hidden_size_1=64, hidden_size_2=32):
        super(LSTMAutoencoderModel, self).__init__()
        self.encoder_lstm1 = nn.LSTM(n_features, hidden_size_1, batch_first=True)
        self.encoder_lstm2 = nn.LSTM(hidden_size_1, hidden_size_2, batch_first=True)
        self.decoder_lstm1 = nn.LSTM(hidden_size_2, hidden_size_2, batch_first=True)
        self.decoder_lstm2 = nn.LSTM(hidden_size_2, hidden_size_1, batch_first=True)
        self.output_layer = nn.Linear(hidden_size_1, n_features)
        
    def forward(self, x):
        x, (hidden1, cell1) = self.encoder_lstm1(x)
        x, (hidden2, cell2) = self.encoder_lstm2(x)
        encoded = hidden2
        batch_size = x.size(0)
        sequence_length = x.size(1)
        decoder_input = encoded.repeat(sequence_length, 1, 1).permute(1, 0, 2)
        x, _ = self.decoder_lstm1(decoder_input)
        x, _ = self.decoder_lstm2(x)
        x = self.output_layer(x)
        return x

# Test configurations
BATCH_SIZES = [1, 8, 32]
SEQUENCE_LENGTH = 30
N_FEATURES = 5
N_ITERATIONS = 100

print(f"\nBenchmark Configuration:")
print(f"  Sequence Length: {SEQUENCE_LENGTH}")
print(f"  Features: {N_FEATURES}")
print(f"  Iterations: {N_ITERATIONS}")

results = {}

for device_name in DEVICES:
    device = torch.device(device_name)
    print(f"\n{'=' * 70}")
    print(f"Testing on: {device_name.upper()}")
    print(f"{'=' * 70}")
    
    # Create model
    model = LSTMAutoencoderModel().to(device)
    model.eval()
    
    model_params = sum(p.numel() for p in model.parameters())
    print(f"Model Parameters: {model_params:,}")
    
    results[device_name] = {}
    
    for batch_size in BATCH_SIZES:
        # Create dummy data
        data = torch.randn(batch_size, SEQUENCE_LENGTH, N_FEATURES).to(device)
        
        # Warmup
        for _ in range(10):
            with torch.no_grad():
                _ = model(data)
        
        if device_name == 'cuda':
            torch.cuda.synchronize()
        
        # Benchmark inference
        start_time = time.time()
        
        with torch.no_grad():
            for _ in range(N_ITERATIONS):
                output = model(data)
        
        if device_name == 'cuda':
            torch.cuda.synchronize()
        
        elapsed_time = time.time() - start_time
        avg_time = (elapsed_time / N_ITERATIONS) * 1000  # ms
        fps = 1000 / avg_time if avg_time > 0 else 0
        
        results[device_name][batch_size] = {
            'avg_time_ms': avg_time,
            'fps': fps
        }
        
        print(f"\nBatch Size: {batch_size}")
        print(f"  Total Time: {elapsed_time:.2f}s")
        print(f"  Avg Time per Inference: {avg_time:.2f}ms")
        print(f"  Throughput: {fps:.1f} inferences/second")
        
        if device_name == 'cuda':
            mem_allocated = torch.cuda.memory_allocated() / 1024**2
            mem_reserved = torch.cuda.memory_reserved() / 1024**2
            print(f"  GPU Memory Allocated: {mem_allocated:.2f} MB")
            print(f"  GPU Memory Reserved: {mem_reserved:.2f} MB")

# Summary comparison
if len(DEVICES) > 1:
    print(f"\n{'=' * 70}")
    print("PERFORMANCE COMPARISON SUMMARY")
    print(f"{'=' * 70}")
    
    print(f"\n{'Batch Size':<12} {'CPU (ms)':<12} {'GPU (ms)':<12} {'Speedup':<12}")
    print("-" * 50)
    
    for batch_size in BATCH_SIZES:
        cpu_time = results['cpu'][batch_size]['avg_time_ms']
        gpu_time = results['cuda'][batch_size]['avg_time_ms']
        speedup = cpu_time / gpu_time if gpu_time > 0 else 0
        
        print(f"{batch_size:<12} {cpu_time:<12.2f} {gpu_time:<12.2f} {speedup:<12.2f}x")
    
    # Real-world scenario
    print(f"\n{'=' * 70}")
    print("REAL-WORLD SCENARIO: Real-time Driver Monitoring")
    print(f"{'=' * 70}")
    
    batch_size = 1  # Real-time is typically batch size 1
    cpu_fps = results['cpu'][batch_size]['fps']
    gpu_fps = results['cuda'][batch_size]['fps']
    
    print(f"\nReal-time Performance (Batch Size = 1):")
    print(f"  CPU: {cpu_fps:.1f} FPS")
    print(f"  GPU: {gpu_fps:.1f} FPS")
    print(f"  Speedup: {gpu_fps/cpu_fps:.2f}x faster on GPU")
    
    if gpu_fps >= 30:
        print(f"\n  ✅ GPU achieves real-time performance (>30 FPS)")
    else:
        print(f"\n  ⚠️ GPU performance below 30 FPS threshold")
    
    if cpu_fps >= 30:
        print(f"  ✅ CPU achieves real-time performance (>30 FPS)")
    else:
        print(f"  ⚠️ CPU performance below 30 FPS threshold")
    
    # Training estimate
    print(f"\n{'=' * 70}")
    print("TRAINING TIME ESTIMATE")
    print(f"{'=' * 70}")
    
    # Assume 1000 sequences, 50 epochs, batch size 32
    training_sequences = 1000
    epochs = 50
    train_batch = 32
    batches_per_epoch = training_sequences // train_batch
    
    cpu_time_per_batch = results['cpu'][32]['avg_time_ms'] / 1000  # seconds
    gpu_time_per_batch = results['cuda'][32]['avg_time_ms'] / 1000
    
    cpu_training_time = cpu_time_per_batch * batches_per_epoch * epochs / 60  # minutes
    gpu_training_time = gpu_time_per_batch * batches_per_epoch * epochs / 60
    
    print(f"\nEstimated training time (1000 sequences, 50 epochs, batch=32):")
    print(f"  CPU: {cpu_training_time:.1f} minutes")
    print(f"  GPU: {gpu_training_time:.1f} minutes")
    print(f"  Time Saved: {cpu_training_time - gpu_training_time:.1f} minutes")
    print(f"  Speedup: {cpu_training_time / gpu_training_time:.2f}x faster")

print(f"\n{'=' * 70}")
print("Benchmark Complete!")
print(f"{'=' * 70}")
