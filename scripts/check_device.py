import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print(f"VRAM            : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    import platform, psutil
    print(f"CPU             : {platform.processor()}")
    print(f"RAM             : {psutil.virtual_memory().total / 1e9:.1f} GB")
print(f"Device that will be used: {'cuda' if torch.cuda.is_available() else 'cpu'}")
