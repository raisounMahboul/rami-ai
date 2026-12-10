"""Which logical CPUs are performance cores? (Windows only, no extra packages.)

Windows gives every logical CPU an "efficiency class": on hybrid Intel chips, the performance
cores (P-cores) have the highest class and the efficient cores (E-cores) the lowest.
Run it:  python -m bench.cpu_cores
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes


class _CpuSet(ctypes.Structure):
    # SYSTEM_CPU_SET_INFORMATION (the CpuSet part we need), from the Windows SDK.
    _fields_ = [
        ("Size", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("Id", wintypes.DWORD),
        ("Group", wintypes.WORD),
        ("LogicalProcessorIndex", ctypes.c_ubyte),
        ("CoreIndex", ctypes.c_ubyte),
        ("LastLevelCacheIndex", ctypes.c_ubyte),
        ("NumaNodeIndex", ctypes.c_ubyte),
        ("EfficiencyClass", ctypes.c_ubyte),
    ]


def logical_cpus() -> list[dict]:
    """One entry per logical CPU: index, physical core, efficiency class."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    size = wintypes.ULONG(0)
    kernel32.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
    buffer = (ctypes.c_byte * size.value)()
    if not kernel32.GetSystemCpuSetInformation(buffer, size, ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_last_error())
    cpus, offset = [], 0
    while offset < size.value:
        entry = _CpuSet.from_buffer(buffer, offset)
        cpus.append({"cpu": entry.LogicalProcessorIndex, "core": entry.CoreIndex,
                     "efficiency_class": entry.EfficiencyClass})
        offset += entry.Size
    return cpus


def performance_cpus() -> list[int]:
    """Logical CPU indexes of the performance cores (all CPUs if the chip is not hybrid)."""
    cpus = logical_cpus()
    best = max(c["efficiency_class"] for c in cpus)
    return [c["cpu"] for c in cpus if c["efficiency_class"] == best]


def pin_to(cpus: list[int]) -> None:
    """Restrict the current process (and processes it starts later) to these logical CPUs."""
    mask = sum(1 << c for c in cpus)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask):
        raise OSError(ctypes.get_last_error())


if __name__ == "__main__":
    if sys.platform != "win32":
        sys.exit("Windows only")
    for c in logical_cpus():
        print(c)
    print("performance CPUs:", performance_cpus())
