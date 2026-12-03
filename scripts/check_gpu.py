"""Print GPU details before committing to full-model fine-tuning."""
import torch

print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(f'{index}: {properties.name} ({properties.total_memory / 2 ** 30:.1f} GiB VRAM)')
else:
    print('No NVIDIA CUDA GPU detected by this Python environment.')
    print('You can still record and preprocess locally; use a suitable GPU for training.')
