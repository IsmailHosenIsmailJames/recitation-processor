import torch
import logging

logger = logging.getLogger(__name__)

def get_device_info():
    """
    Detects best available hardware accelerator:
      - CUDA -> 'cuda' (float16)
      - Apple Silicon MPS -> 'mps' (float32)
      - Fallback -> 'cpu' (float32)
    Returns:
        tuple (device_name: str, torch_dtype: torch.dtype, compute_type_str: str)
    """
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        compute_type = "float16"
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "NVIDIA GPU"
        logger.info(f"🚀 Using CUDA acceleration on {gpu_name} (float16)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
        compute_type = "float32"
        logger.info("🍎 Using Apple Silicon MPS acceleration (float32)")
    else:
        device = "cpu"
        dtype = torch.float32
        compute_type = "float32"
        logger.info("💻 Using CPU execution (float32)")

    return device, dtype, compute_type

DEVICE, TORCH_DTYPE, COMPUTE_TYPE = get_device_info()
