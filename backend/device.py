import os
import platform
import subprocess
import logging
import torch
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class CPUConfigManager:
    """Manages dynamic CPU resource allocation and hardware detection."""
    def __init__(self):
        self.logical_threads = os.cpu_count() or 4
        self.physical_cores = max(1, self.logical_threads // 2)
        try:
            import psutil
            phys = psutil.cpu_count(logical=False)
            if phys:
                self.physical_cores = phys
        except Exception as e:
            logger.warning(f"Could not query psutil for physical cores: {e}")

        self.cpu_model = self._detect_cpu_model()
        # Default allocation: 8 threads (or physical cores count) for balanced high performance
        self.active_threads = min(8, self.logical_threads)
        self.recompute_workers()

    def _detect_cpu_model(self) -> str:
        """Extracts human-readable CPU model string."""
        if platform.system() == "Darwin":
            try:
                out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                if out:
                    return out
            except Exception:
                pass
        try:
            if os.path.exists("/proc/cpuinfo"):
                with open("/proc/cpuinfo", "r") as f:
                    for line in f:
                        if "model name" in line:
                            return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return platform.processor() or "Multi-Core Processor"

    def recompute_workers(self):
        """Calculates optimal worker count and threads per worker based on active_threads."""
        # Scale parallel workers with active_threads (allocating 2 threads per worker for vectorization)
        # Examples:
        #   2 threads  -> 1 worker x 2 threads
        #   4 threads  -> 2 workers x 2 threads
        #   6 threads  -> 3 workers x 2 threads
        #   8 threads  -> 4 workers x 2 threads
        #  10 threads  -> 5 workers x 2 threads (Apple M4 10-core 100% capacity)
        #  12 threads  -> 6 workers x 2 threads (Turbo Max 12-thread capacity)
        self.num_workers = max(1, min(8, self.active_threads // 2 if self.active_threads >= 4 else 1))
        self.threads_per_worker = max(1, self.active_threads // self.num_workers)
        logger.info(f"CPU Config updated: {self.active_threads} threads allocated ({self.num_workers} parallel workers x {self.threads_per_worker} threads)")

    def set_threads(self, threads: int) -> Dict[str, Any]:
        """Sets the desired thread count to consume."""
        max_threads = max(16, self.logical_threads)
        self.active_threads = max(1, min(max_threads, int(threads)))
        self.recompute_workers()
        return self.get_info()

    def get_info(self) -> Dict[str, Any]:
        """Returns comprehensive hardware metrics and current allocation."""
        cpu_percent = 0.0
        ram_total_gb = 0.0
        ram_available_gb = 0.0
        try:
            import psutil
            cpu_percent = psutil.cpu_percent(interval=None)
            mem = psutil.virtual_memory()
            ram_total_gb = round(mem.total / (1024 ** 3), 1)
            ram_available_gb = round(mem.available / (1024 ** 3), 1)
        except Exception:
            pass

        return {
            "cpu_model": self.cpu_model,
            "physical_cores": self.physical_cores,
            "logical_threads": self.logical_threads,
            "active_threads": self.active_threads,
            "num_workers": self.num_workers,
            "threads_per_worker": self.threads_per_worker,
            "cpu_percent": cpu_percent,
            "ram_total_gb": ram_total_gb,
            "ram_available_gb": ram_available_gb,
            "device": DEVICE,
            "compute_type": COMPUTE_TYPE
        }

def ensure_vulkan_icd_env() -> Optional[str]:
    """
    Fixes stale Mesa Vulkan ICD paths on Arch/CachyOS Linux where Mesa 26+
    renamed radeon_icd.x86_64.json to radeon_icd.json.
    Returns the active ICD path if resolved, otherwise None.
    """
    icd_dir = "/usr/share/vulkan/icd.d"
    cur_icd = os.environ.get("VK_ICD_FILENAMES", "")
    if cur_icd:
        parts = [p for p in cur_icd.split(":") if p]
        if parts and all(os.path.exists(p) for p in parts):
            return cur_icd
        # Replace stale radeon_icd.x86_64.json with radeon_icd.json if present
        if any("radeon_icd.x86_64.json" in p and not os.path.exists(p) for p in parts):
            candidate = os.path.join(icd_dir, "radeon_icd.json")
            if os.path.exists(candidate):
                os.environ["VK_ICD_FILENAMES"] = candidate
                logger.info(f"Updated stale VK_ICD_FILENAMES to {candidate}")
                return candidate
    elif os.path.isdir(icd_dir):
        for fname in ("radeon_icd.json", "radeon_icd.x86_64.json"):
            candidate = os.path.join(icd_dir, fname)
            if os.path.exists(candidate):
                return candidate
    return None


def _get_models_root() -> str:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.environ.get("RECITATION_MODELS_DIR") or os.environ.get("RECITATION_DATA_DIR") or project_root


def get_cohere_gguf_path(model_id: str) -> str:
    """Returns expected local GGUF file path for a Cohere Transcribe 2.0 model."""
    filename_map = {
        "cohere-2b": "cohere-transcribe-2-q4_k.gguf",
        "cohere-nano": "cohere-transcribe-2-nano-q8_0.gguf",
    }
    fname = filename_map.get(model_id, filename_map["cohere-2b"])
    return os.path.join(_get_models_root(), "models", "cohere_gguf", fname)


def detect_vulkan_gpu() -> Dict[str, Any]:
    """Checks for a working Vulkan GPU device (Linux AMD/Intel/NVIDIA or macOS MoltenVK)."""
    ensure_vulkan_icd_env()
    info: Dict[str, Any] = {"available": False, "device_name": None}
    if platform.system() == "Linux":
        try:
            out = subprocess.check_output(
                ["vulkaninfo", "--summary"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            )
            for line in out.splitlines():
                if "deviceName" in line and "=" in line:
                    name = line.split("=", 1)[1].strip()
                    if "llvmpipe" not in name.lower():
                        info["available"] = True
                        info["device_name"] = name
                        return info
        except Exception:
            pass
    return info


def is_crispasr_available() -> bool:
    """Returns True if the optional crispasr package can be imported."""
    try:
        ensure_vulkan_icd_env()
        import importlib.util
        return importlib.util.find_spec("crispasr") is not None
    except Exception:
        return False


_VULKAN_INFO_CACHE: Optional[Dict[str, Any]] = None


def get_vulkan_info() -> Dict[str, Any]:
    global _VULKAN_INFO_CACHE
    if _VULKAN_INFO_CACHE is None:
        _VULKAN_INFO_CACHE = detect_vulkan_gpu()
    return _VULKAN_INFO_CACHE


def get_cohere_runtime_info() -> Dict[str, Any]:
    """Reports availability of CrispASR Vulkan runtime and local Cohere GGUF models."""
    vk = get_vulkan_info()
    crisp_ok = is_crispasr_available()
    path_2b = get_cohere_gguf_path("cohere-2b")
    path_nano = get_cohere_gguf_path("cohere-nano")
    return {
        "crispasr_installed": crisp_ok,
        "vulkan_available": bool(vk.get("available")),
        "vulkan_device": vk.get("device_name"),
        "cohere_2b_available": crisp_ok and os.path.exists(path_2b),
        "cohere_nano_available": crisp_ok and os.path.exists(path_nano),
        "cohere_2b_path": path_2b,
        "cohere_nano_path": path_nano,
    }


def get_device_info():
    """Detects best available hardware accelerator."""
    ensure_vulkan_icd_env()
    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        compute_type = "float16"
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.device_count() > 0 else "NVIDIA GPU"
        logger.info(f"🚀 Using CUDA acceleration on {gpu_name} (float16)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
        compute_type = "float16"
        logger.info("🍎 Using Apple Silicon MPS acceleration (float16)")
    else:
        vk = get_vulkan_info()
        if vk.get("available") and is_crispasr_available():
            device = "vulkan"
            dtype = torch.float32
            compute_type = "q4_k/q8_0"
            logger.info(f"🌋 Using Vulkan GPU acceleration on {vk.get('device_name')} (Cohere GGUF + CPU INT8 fallback)")
        else:
            device = "cpu"
            dtype = torch.float32
            compute_type = "int8"
            logger.info("💻 Using Multi-Core CPU CTranslate2 INT8 execution")

    return device, dtype, compute_type

DEVICE, TORCH_DTYPE, COMPUTE_TYPE = get_device_info()

def is_apple_silicon() -> bool:
    """Checks if running on Apple Silicon (macOS ARM64)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"

def get_default_model_choice() -> str:
    """Returns recommended default model: cohere-2b when available, else cohere-nano, else tarteel-base."""
    rt = get_cohere_runtime_info()
    if rt["cohere_2b_available"]:
        return "cohere-2b"
    if rt["cohere_nano_available"]:
        return "cohere-nano"
    return "tarteel-base"

# Global CPU Configuration instance
CPU_CONFIG = CPUConfigManager()

def get_cpu_config() -> CPUConfigManager:
    return CPU_CONFIG

def get_num_workers() -> int:
    return CPU_CONFIG.num_workers

def get_threads_per_worker() -> int:
    return CPU_CONFIG.threads_per_worker

# Maintain backwards compatibility aliases
CPU_COUNT = CPU_CONFIG.logical_threads
NUM_WORKERS = CPU_CONFIG.num_workers
CPU_THREADS_PER_WORKER = CPU_CONFIG.threads_per_worker
