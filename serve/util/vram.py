"""Who holds the GPUs' memory: per-process figures from AMD SMI, for the sleep and wake checks and their messages."""
from __future__ import annotations

import ctypes
import os

from serve.util.telemetry import (AMDSMI_MAX_STRING_LENGTH, AMDSMI_STATUS_SUCCESS, _load_amdsmi,
                                  _processor_handles)


class _MemoryUsage(ctypes.Structure):
    _fields_ = [("gtt_mem", ctypes.c_uint64), ("cpu_mem", ctypes.c_uint64), ("vram_mem", ctypes.c_uint64),
                ("reserved", ctypes.c_uint32 * 10)]


class _ProcInfo(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH), ("pid", ctypes.c_uint32),
                ("mem", ctypes.c_uint64),
                ("gfx", ctypes.c_uint64), ("enc", ctypes.c_uint64), ("engine_reserved", ctypes.c_uint32 * 12),
                ("memory_usage", _MemoryUsage),
                ("container_name", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH), ("cu_occupancy", ctypes.c_uint32),
                ("evicted_time", ctypes.c_uint32), ("sdma_usage", ctypes.c_uint64),
                ("reserved", ctypes.c_uint32 * 8)]


def _command(pid: int) -> str:
    """The first words of a process's command line, else its pid alone."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            words = f.read().decode("utf-8", "replace").split("\0")
        return " ".join(w for w in words[:3] if w)[:80] or f"pid {pid}"
    except OSError:
        return f"pid {pid}"


def _handle(index: int):
    """The AMD SMI handle of GPU `index`, or None when the library has no such card."""
    lib = _load_amdsmi()
    if lib is None:
        return None, None
    handles = _processor_handles(lib)
    if not (0 <= index < len(handles)):
        return None, None
    return lib, handles[index]


def processes(index: int) -> list[tuple[int, int | None]]:
    """(pid, bytes of memory) of the compute processes on GPU `index`; [] when AMD SMI cannot say."""
    lib, handle = _handle(index)
    if lib is None or handle is None:
        return []
    n = ctypes.c_uint32(256)
    arr = (_ProcInfo * 256)()
    try:
        status = lib.amdsmi_get_gpu_process_list(ctypes.c_void_p(handle), ctypes.byref(n), arr)
    except (AttributeError, OSError):
        return []
    if status not in (AMDSMI_STATUS_SUCCESS, 13):        # 13: more processes than the buffer, the first 256 are filled
        return []
    out = []
    for i in range(min(n.value, 256)):
        pid = int(arr[i].pid)
        if pid == 0:
            continue
        used = arr[i].memory_usage.vram_mem or arr[i].mem
        out.append((pid, int(used) if used else None))
    return out


def gpu_count() -> int:
    """The GPUs AMD SMI lists."""
    lib = _load_amdsmi()
    return 0 if lib is None else len(_processor_handles(lib))


def process_by_gpu(pid: int, gpus: list[int] | None = None) -> dict[int, int] | None:
    """The memory process `pid` holds on each GPU, in MiB ({gpu: MiB}, the GPUs it is on); None when AMD SMI does not
    list the process anywhere or cannot read its memory: the caller must not take that for zero."""
    gpus = list(range(gpu_count())) if gpus is None else gpus
    out: dict[int, int] = {}
    for g in gpus:
        mine = [b for p, b in processes(g) if p == pid]
        if not mine:
            continue
        if any(b is None for b in mine):
            return None
        out[g] = sum(mine) >> 20
    return out or None


def process_mib(pid: int, gpus: list[int] | None = None) -> int | None:
    """The memory process `pid` holds across `gpus` in MiB; None as for process_by_gpu."""
    by = process_by_gpu(pid, gpus)
    return None if by is None else sum(by.values())


def free_mib(index: int) -> int | None:
    """Free memory on GPU `index` in MiB; None when unreadable."""
    from serve.util.telemetry import _AmdSmi
    try:
        smi = _AmdSmi(index)
        if not smi.ok():
            return None
        vr = smi.read()
        total, used = vr.get("mem_total"), vr.get("mem_used")
        if total is None or used is None:
            return None
        return int(total - used) >> 20
    except Exception:
        return None


def holders(gpus: list[int] | None = None, ignore: int | None = None) -> str:
    """The processes holding GPU memory, as "pid 123 (python -m ...) 20.0 GiB on GPU 0; ..."; "" when none is listed."""
    gpus = list(range(gpu_count())) if gpus is None else gpus
    rows = []
    for g in gpus:
        for pid, used in processes(g):
            if pid != ignore and pid != os.getpid():
                size = "an unreadable amount" if used is None else f"{used / 2**30:.1f} GiB"
                rows.append(f"pid {pid} ({_command(pid)}) {size} on GPU {g}")
    return "; ".join(rows)
