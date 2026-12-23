"""Makes CUDA start under WSL when Ubuntu's own NVIDIA packages are installed next to WSL's driver."""

import ctypes
from pathlib import Path

WSL_LIBRARIES = Path("/usr/lib/wsl/lib")
COMPILERS = ("libnvidia-ptxjitcompiler.so.1", "libnvidia-nvvm.so.4", "libnvidia-nvvm70.so.4")


def driver_folder(maps: str) -> Path | None:
    """The folder of the WSL driver a process has loaded, from its /proc/self/maps."""
    for line in maps.splitlines():
        path = line.split(maxsplit=5)[-1]
        if path.startswith("/usr/lib/wsl/drivers/") and Path(path).name.startswith("libcuda.so"):
            return Path(path).parent
    return None


def use_wsl_driver() -> None:
    """Loads the compiler libraries that belong to WSL's driver. Call it before the first use of CUDA.

    CUDA asks for them by name only, and then the system's folder wins: a libnvidia-ptxjitcompiler of another driver
    version from Ubuntu's libnvidia-compute package ends in a segmentation fault. A library that is loaded already is
    not searched again. Does nothing outside WSL.
    """
    if not (WSL_LIBRARIES / "libcuda.so.1").exists():
        return
    ctypes.CDLL(str(WSL_LIBRARIES / "libcuda.so.1")).cuInit(0)
    folder = driver_folder(Path("/proc/self/maps").read_text())
    for name in COMPILERS:
        if folder and (folder / name).exists():
            ctypes.CDLL(str(folder / name))
