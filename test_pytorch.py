"""
Quick test script to verify PyTorch CUDA setup
"""

import torch
import torch.nn as nn

print("=" * 60)
print("PyTorch CUDA Setup Verification")
print("=" * 60)

# Check PyTorch version
print(f"\n✓ PyTorch Version: {torch.__version__}")

# Check CUDA availability
cuda_available = torch.cuda.is_available()
print(f"✓ CUDA Available: {cuda_available}")

if cuda_available:
    print(f"✓ CUDA Version: {torch.version.cuda}")
    print(f"✓ Device Count: {torch.cuda.device_count()}")
    print(f"✓ Current Device: {torch.cuda.current_device()}")
    print(f"✓ Device Name: {torch.cuda.get_device_name(0)}")
    
    # Get memory info
    memory_allocated = torch.cuda.memory_allocated(0) / 1024**2
    memory_reserved = torch.cuda.memory_reserved(0) / 1024**2
    print(f"✓ Memory Allocated: {memory_allocated:.2f} MB")
    print(f"✓ Memory Reserved: {memory_reserved:.2f} MB")
    
    # Test tensor operations on GPU
    print("\n" + "=" * 60)
    print("Testing GPU Operations")
    print("=" * 60)
    
    device = torch.device("cuda")
    x = torch.randn(1000, 1000).to(device)
    y = torch.randn(1000, 1000).to(device)
    
    import time
    start = time.time()
    z = torch.matmul(x, y)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    print(f"✓ GPU Matrix Multiplication (1000x1000): {gpu_time*1000:.2f} ms")
    
    # Test simple model on GPU
    print("\n" + "=" * 60)
    print("Testing LSTM Model on GPU")
    print("=" * 60)
    
    class SimpleLSTM(nn.Module):
        def __init__(self):
            super(SimpleLSTM, self).__init__()
            self.lstm = nn.LSTM(5, 64, batch_first=True)
            self.fc = nn.Linear(64, 5)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.fc(out[:, -1, :])
            return out
    
    model = SimpleLSTM().to(device)
    test_input = torch.randn(32, 30, 5).to(device)
    
    start = time.time()
    output = model(test_input)
    torch.cuda.synchronize()
    inference_time = time.time() - start
    
    print(f"✓ Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"✓ Input Shape: {test_input.shape}")
    print(f"✓ Output Shape: {output.shape}")
    print(f"✓ Inference Time (batch=32): {inference_time*1000:.2f} ms")
    
    print("\n✅ All GPU tests passed!")
    
else:
    print("\n⚠️ CUDA not available. Will use CPU.")
    print("The system will still work but training will be slower.")
    
    # Test on CPU
    device = torch.device("cpu")
    x = torch.randn(100, 100)
    y = torch.randn(100, 100)
    z = torch.matmul(x, y)
    print(f"✓ CPU operations working correctly")

print("\n" + "=" * 60)
print("Setup verification complete!")
print("You can now run: python maincode.py")
print("=" * 60)
