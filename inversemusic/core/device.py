"""Detección inteligente de hardware multiplataforma (Windows NVIDIA CUDA, macOS Apple Silicon MPS, CPU)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class DeviceProfile:
    """Perfil de cómputo del equipo del usuario y recomendación óptima de ACE-Step 1.5."""

    os_name: str
    arch: str
    backend: str  # "cuda", "mps", "cpu"
    device_name: str
    vram_gb: float
    ram_gb: float
    cpu_cores: int
    recommended_model_id: str
    recommended_dtype: str
    use_cpu_offload: bool
    torch_available: bool
    diffusers_available: bool
    acestep_available: bool

    def summary_line(self) -> str:
        if self.backend == "cuda":
            return f"CUDA · {self.device_name} ({self.vram_gb:.1f} GB VRAM) → {self.recommended_model_id}"
        if self.backend == "mps":
            return f"Apple Silicon MPS · {self.device_name} ({self.ram_gb:.0f} GB RAM unificada) → {self.recommended_model_id}"
        return f"CPU · {self.cpu_cores} núcleos ({self.ram_gb:.0f} GB RAM) → {self.recommended_model_id}"

    def to_dict(self) -> dict:
        return asdict(self)


def _detect_system_ram_gb() -> float:
    sys_name = platform.system()
    try:
        if sys_name == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / (1024**3), 1)
        if sys_name == "Linux" and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
        if sys_name == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / (1024**3), 1)
    except Exception:
        pass
    return 16.0


def _detect_nvidia_smi() -> tuple[str, float] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0].split(",")
        name = first[0].strip()
        vram_gb = round(float(first[1].strip()) / 1024.0, 1)
        return name, vram_gb
    except Exception:
        return None


def _module_available(module_name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module_name) is not None


def detect_device_profile() -> DeviceProfile:
    """Inspecciona el hardware real y selecciona el mejor backend sin crashear si falta PyTorch."""
    os_name = platform.system()
    arch = platform.machine()
    ram_gb = _detect_system_ram_gb()
    cpu_cores = os.cpu_count() or 4

    torch_avail = _module_available("torch")
    diffusers_avail = _module_available("diffusers")
    acestep_avail = _module_available("acestep")

    backend = "cpu"
    device_name = platform.processor() or f"{os_name} {arch} CPU"
    vram_gb = 0.0

    if torch_avail:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                backend = "cuda"
                props = torch.cuda.get_device_properties(0)
                device_name = props.name
                vram_gb = round(props.total_memory / (1024**3), 1)
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                backend = "mps"
                device_name = f"Apple Silicon ({arch})"
                vram_gb = round(ram_gb * 0.72, 1)
        except Exception:
            pass
    else:
        # Incluso sin PyTorch instalado aún, detectamos GPU NVIDIA o Apple Silicon para guiar la instalación
        nv = _detect_nvidia_smi()
        if nv is not None:
            backend = "cuda"
            device_name, vram_gb = nv
        elif os_name == "Darwin" and arch == "arm64":
            backend = "mps"
            device_name = "Apple Silicon (MPS listo al instalar PyTorch)"
            vram_gb = round(ram_gb * 0.72, 1)

    # Selección óptima de checkpoint ACE-Step 1.5 (todos bajo licencia MIT comercial)
    if backend == "cuda":
        if vram_gb >= 12.0:
            rec_model = "acestep-v15-xl-turbo"
            rec_dtype = "bfloat16"
            offload = False
        elif vram_gb >= 6.0:
            rec_model = "acestep-v15-turbo"
            rec_dtype = "float16"
            offload = True
        else:
            rec_model = "acestep-v15-turbo"
            rec_dtype = "float16"
            offload = True
    elif backend == "mps":
        if ram_gb >= 24.0:
            rec_model = "acestep-v15-xl-turbo"
            rec_dtype = "float16"
            offload = False
        else:
            rec_model = "acestep-v15-turbo"
            rec_dtype = "float16"
            offload = True
    else:
        rec_model = "studio-hybrid-synth"
        rec_dtype = "float32"
        offload = True

    return DeviceProfile(
        os_name=os_name,
        arch=arch,
        backend=backend,
        device_name=device_name,
        vram_gb=vram_gb,
        ram_gb=ram_gb,
        cpu_cores=cpu_cores,
        recommended_model_id=rec_model,
        recommended_dtype=rec_dtype,
        use_cpu_offload=offload,
        torch_available=torch_avail,
        diffusers_available=diffusers_avail,
        acestep_available=acestep_avail,
    )
