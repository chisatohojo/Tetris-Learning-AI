"""Windows commit and GPU headroom for the unattended scheduler."""

import ctypes
import msvcrt
import subprocess
from contextlib import contextmanager
from ctypes import wintypes
from dataclasses import asdict, dataclass, fields

import psutil

GIB = 2**30
MIB = 2**20
COMMIT_START_RESERVE = 2 * GIB
COMMIT_EMERGENCY_RESERVE = 1 * GIB


@contextmanager
def run_lock(output):
    """Match the trainer's file lock without importing torch in the supervisor."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a+b") as stream:
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


class PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        *((name, ctypes.c_size_t) for name in (
            "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
            "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
            "KernelNonpaged", "PageSize",
        )),
        ("HandleCount", wintypes.DWORD), ("ProcessCount", wintypes.DWORD),
        ("ThreadCount", wintypes.DWORD),
    ]


def windows_commit():
    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    query = psapi.GetPerformanceInfo
    query.argtypes = (ctypes.POINTER(PerformanceInformation), wintypes.DWORD)
    query.restype = wintypes.BOOL
    if not query(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return info.CommitTotal * info.PageSize, info.CommitLimit * info.PageSize


@dataclass(frozen=True)
class Headroom:
    ram: int
    commit: int
    vram: int

    def peak_use_since(self, before):
        return Headroom(*(max(getattr(before, f.name) - getattr(self, f.name), 0)
                          for f in fields(self)))

    def maximum(self, other):
        return Headroom(*(max(getattr(self, f.name), getattr(other, f.name)) for f in fields(self)))

    def allows(self, minimum, peak):
        return all(getattr(self, f.name) >= getattr(minimum, f.name) + getattr(peak, f.name)
                   for f in fields(self))


def measure():
    used, limit = windows_commit()
    command = ["nvidia-smi", "--query-gpu=name,memory.free,utilization.gpu,temperature.gpu",
               "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, check=True, text=True, timeout=8,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    name, free, utilization, temperature = (s.strip() for s in result.stdout.splitlines()[0].split(","))
    if "RTX 4060" not in name:
        raise RuntimeError(f"Expected RTX 4060, found {name}")
    headroom = Headroom(psutil.virtual_memory().available, max(limit - used, 0), int(free) * MIB)
    return headroom, {**asdict(headroom), "committed": used, "commit_limit": limit,
                      "gpu_pct": int(utilization), "temperature": int(temperature)}


def allocation_failure(message):
    text = message.lower()
    return any(term in text for term in ("out of memory", "bad allocation", "alloc_failed",
                                        "paging file is too small", "error 1455", "not enough memory"))


def lower_cap(cap, active):
    return max(1, min(cap - 1, active - 1))
