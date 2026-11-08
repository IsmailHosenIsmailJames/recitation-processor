import os
import torch
import logging

logger = logging.getLogger(__name__)

CPU_COUNT = os.cpu_count() or 4
# On multi-core systems, allocate up to 4 parallel workers, each with 2+ threads
NUM_WORKERS = min(4, max(1, CPU_COUNT // 2))
CPU_THREADS_PER_WORKER = max(1, CPU_COUNT // NUM_WORKERS)

def get_device_info():
    """
    Detects best available hardware accelerator:
      - CUDA -> 'cuda' (float16)
      - Apple Silicon MPS -> 'mps' (float32)
      - Fallback -> 'cpu' (int8 for CTranslate2 vector acceleration)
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
        compute_type = "int8"
        logger.info(f"💻 Using Multi-Core CPU CTranslate2 INT8 execution ({CPU_COUNT} cores, {NUM_WORKERS} workers x {CPU_THREADS_PER_WORKER} threads)")

    return device, dtype, compute_type

DEVICE, TORCH_DTYPE, COMPUTE_TYPE = get_device_info()
