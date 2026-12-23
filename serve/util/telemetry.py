"""Hardware readings for GET /metrics, sampled once a second on a background thread.

GPU readings come from AMD SMI (libamd_smi) through ctypes; CPU, RAM and disk come from psutil, falling back to
/proc (no disk rate).
Unreadable values are None and never stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import glob
import os
import platform
import re
import sys
import threading
import time

HISTORY = 60


# ------------------------------------------------------------------------------------------------ AMD SMI
# AMD SMI (libamd_smi) is the management library of the AMD driver.  The structs and the constants below are its
# C ABI (amd_smi/amdsmi.h).
AMDSMI_INIT_AMD_GPUS = 1 << 1
AMDSMI_STATUS_SUCCESS = 0
AMDSMI_TEMP_CURRENT = 0
AMDSMI_TEMPERATURE_TYPE_EDGE = 0
AMDSMI_TEMPERATURE_TYPE_JUNCTION = 1
AMDSMI_CLK_TYPE_SYS = 0
AMDSMI_CLK_TYPE_MEM = 4
AMDSMI_MAX_NUM_FREQUENCIES = 33
AMDSMI_MAX_STRING_LENGTH = 256

def _amdsmi_paths():
    """Every place libamd_smi is looked for: the ROCm SDK of this Python environment (its site-packages, the SDK the
    engine was built against), the ROCm roots the environment names, then the loader's own search."""
    names = ("libamd_smi.so.27", "libamd_smi.so")
    dirs = []
    for entry in sys.path:
        if not entry:
            continue
        for sdk in ("_rocm_sdk_devel", "_rocm_sdk_core"):
            dirs.append(os.path.join(entry, sdk, "lib"))
            dirs.append(os.path.join(entry, sdk, "lib64"))
    for root in (os.environ.get("BASALT_ROCM_PATH"), os.environ.get("ROCM_PATH"), "/opt/rocm"):
        if not root:
            continue
        dirs += [os.path.join(root, "lib"), os.path.join(root, "lib64")]
    paths = [os.path.join(d, n) for d in dirs for n in names]
    paths += list(names)
    return paths


_smi_lock = threading.Lock()
_smi_lib = None
_smi_ready = False


def _declare(lib):
    """The signatures of the AMD SMI functions this module calls (a handle is a pointer)."""
    vp, u32, i64, u64, i32 = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int64), \
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int
    sigs = {
        "amdsmi_init": ([ctypes.c_uint64], i32),
        "amdsmi_get_socket_handles": ([u32, vp], i32),
        "amdsmi_get_processor_handles": ([vp, u32, vp], i32),
        "amdsmi_get_gpu_device_bdf": ([vp, vp], i32),
        "amdsmi_get_gpu_asic_info": ([vp, vp], i32),
        "amdsmi_get_gpu_driver_info": ([vp, vp], i32),
        "amdsmi_get_lib_version": ([vp], i32),
        "amdsmi_get_clock_info": ([vp, i32, vp], i32),
        "amdsmi_get_gpu_activity": ([vp, vp], i32),
        "amdsmi_get_gpu_vram_usage": ([vp, vp], i32),
        "amdsmi_get_temp_metric": ([vp, i32, i32, i64], i32),
        "amdsmi_get_power_info": ([vp, vp], i32),
        "amdsmi_get_gpu_pci_bandwidth": ([vp, vp], i32),
        "amdsmi_get_gpu_pci_throughput": ([vp, u64, u64, u64], i32),
        "amdsmi_get_gpu_process_list": ([vp, u32, vp], i32),
    }
    for name, (args, ret) in sigs.items():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = args
            fn.restype = ret


def _load_amdsmi():
    """Load and initialize libamd_smi once per process; None when it is not installed."""
    global _smi_lib, _smi_ready
    with _smi_lock:
        if _smi_ready:
            return _smi_lib
        lib = None
        for path in _amdsmi_paths():
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        if lib is None:
            _smi_ready = True
            return None
        _declare(lib)
        try:
            if lib.amdsmi_init(ctypes.c_uint64(AMDSMI_INIT_AMD_GPUS)) != AMDSMI_STATUS_SUCCESS:
                return None                             # transient init failure: may retry later
        except (AttributeError, OSError):
            _smi_ready = True
            return None
        _smi_lib = lib
        _smi_ready = True
        return lib


class _VramUsage(ctypes.Structure):
    _fields_ = [("vram_total", ctypes.c_uint32), ("vram_used", ctypes.c_uint32), ("reserved", ctypes.c_uint32 * 2)]


class _EngineUsage(ctypes.Structure):
    _fields_ = [("gfx_activity", ctypes.c_uint32), ("umc_activity", ctypes.c_uint32), ("mm_activity", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32 * 13)]


class _PowerInfo(ctypes.Structure):
    _fields_ = [("socket_power", ctypes.c_uint64), ("current_socket_power", ctypes.c_uint32),
                ("average_socket_power", ctypes.c_uint32), ("gfx_voltage", ctypes.c_uint64),
                ("soc_voltage", ctypes.c_uint64), ("mem_voltage", ctypes.c_uint64), ("power_limit", ctypes.c_uint32),
                ("ubb_power", ctypes.c_uint32), ("reserved", ctypes.c_uint64 * 18)]


class _ClkInfo(ctypes.Structure):
    _fields_ = [("clk", ctypes.c_uint32), ("min_clk", ctypes.c_uint32), ("max_clk", ctypes.c_uint32),
                ("clk_locked", ctypes.c_uint8), ("clk_deep_sleep", ctypes.c_uint8), ("reserved", ctypes.c_uint32 * 4)]


class _Frequencies(ctypes.Structure):
    _fields_ = [("num_supported", ctypes.c_uint32), ("current", ctypes.c_uint32),
                ("frequency", ctypes.c_uint64 * AMDSMI_MAX_NUM_FREQUENCIES)]


class _PcieBandwidth(ctypes.Structure):
    _fields_ = [("transfer_rate", _Frequencies), ("lanes", ctypes.c_uint32 * AMDSMI_MAX_NUM_FREQUENCIES)]


class _AsicInfo(ctypes.Structure):
    _fields_ = [("market_name", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH), ("vendor_id", ctypes.c_uint32),
                ("vendor_name", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH), ("subvendor_id", ctypes.c_uint32),
                ("device_id", ctypes.c_uint64), ("rev_id", ctypes.c_uint32),
                ("asic_serial", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH), ("oam_id", ctypes.c_uint32),
                ("num_of_compute_units", ctypes.c_uint32), ("target_graphics_version", ctypes.c_uint64),
                ("subsystem_id", ctypes.c_uint32), ("flags", ctypes.c_uint64), ("physical_acc_id", ctypes.c_uint32),
                ("chip_rev_id", ctypes.c_uint32), ("external_rev_id", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32 * 15)]


class _DriverInfo(ctypes.Structure):
    _fields_ = [("driver_version", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH),
                ("driver_date", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH),
                ("driver_name", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH),
                ("driver_kernel_version", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH),
                ("amdgpu_driver_version", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH),
                ("driver_build_version", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH),
                ("driver_full_version", ctypes.c_char * AMDSMI_MAX_STRING_LENGTH)]


class _LibVersion(ctypes.Structure):
    _fields_ = [("major", ctypes.c_uint32), ("minor", ctypes.c_uint32), ("release", ctypes.c_uint32),
                ("build", ctypes.c_char_p)]


def _processor_handles(lib):
    """Every GPU's AMD SMI handle, socket after socket; [] when the library lists none."""
    out = []
    sockets = (ctypes.c_void_p * 16)()
    n_sockets = ctypes.c_uint32(16)
    try:
        if lib.amdsmi_get_socket_handles(ctypes.byref(n_sockets), sockets) != AMDSMI_STATUS_SUCCESS:
            return out
    except (AttributeError, OSError):
        return out
    for i in range(min(n_sockets.value, 16)):
        handles = (ctypes.c_void_p * 64)()
        count = ctypes.c_uint32(64)
        try:
            if lib.amdsmi_get_processor_handles(ctypes.c_void_p(sockets[i]), ctypes.byref(count), handles) \
                    != AMDSMI_STATUS_SUCCESS:
                continue
        except (AttributeError, OSError):
            continue
        out += [handles[k] for k in range(min(count.value, 64))]
    return out


def _read_int(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return int(f.read().strip(), 0)
    except (OSError, ValueError):
        return None


def _dpm_mhz(path):
    """The active level of an amdgpu DPM table (`pp_dpm_sclk`: the line marked with `*`), in MHz."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if "*" in line:
                    m = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
                    if m:
                        return int(m.group(1))
    except OSError:
        pass
    return None


class _KernelNode:
    """The card's amdgpu kernel nodes (sysfs) by PCI address, for the readings AMD SMI reports as unsupported on
    this generation (gfx900): GPU busy, power draw and clocks."""

    def __init__(self, bus_id):
        self.dir = os.path.join("/sys/bus/pci/devices", bus_id) if bus_id else None
        self.hwmon = None
        if self.dir and os.path.isdir(self.dir):
            base = os.path.join(self.dir, "hwmon")
            try:
                for name in sorted(os.listdir(base)):
                    if name.startswith("hwmon"):
                        self.hwmon = os.path.join(base, name)
                        break
            except OSError:
                pass

    def ok(self):
        return self.hwmon is not None or (self.dir is not None and os.path.isdir(self.dir))

    def util(self):
        return _read_int(os.path.join(self.dir, "gpu_busy_percent")) if self.dir else None

    def power(self):
        if not self.hwmon:
            return None
        for node in ("power1_average", "power1_input"):
            v = _read_int(os.path.join(self.hwmon, node))
            if v is not None:
                return v / 1_000_000.0
        return None

    def sm_clock(self):
        if self.hwmon:
            v = _read_int(os.path.join(self.hwmon, "freq1_input"))
            if v is not None:
                return v // 1_000_000
        return _dpm_mhz(os.path.join(self.dir, "pp_dpm_sclk")) if self.dir else None

    def mem_clock(self):
        if self.hwmon:
            v = _read_int(os.path.join(self.hwmon, "freq2_input"))
            if v is not None:
                return v // 1_000_000
        return _dpm_mhz(os.path.join(self.dir, "pp_dpm_mclk")) if self.dir else None


class _AmdSmi:
    """One card's readings from AMD SMI, the driver's management library."""

    def __init__(self, index=0):
        self.lib = _load_amdsmi()
        self.dev = None
        if self.lib is None:
            return
        handles = _processor_handles(self.lib)
        if 0 <= index < len(handles):
            self.dev = handles[index]

    def ok(self):
        return self.lib is not None and self.dev is not None

    def bus_id(self):
        """The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by."""
        if not self.ok():
            return None
        bdf = ctypes.c_uint64(0)
        try:
            if self.lib.amdsmi_get_gpu_device_bdf(self.dev, ctypes.byref(bdf)) != AMDSMI_STATUS_SUCCESS:
                return None
        except (AttributeError, OSError):
            return None
        v = bdf.value
        return f"{(v >> 16) & 0xffffffffffff:04x}:{(v >> 8) & 0xff:02x}:{(v >> 3) & 0x1f:02x}.{v & 0x7}"

    def name(self):
        info = _AsicInfo()
        try:
            if self.lib.amdsmi_get_gpu_asic_info(self.dev, ctypes.byref(info)) == AMDSMI_STATUS_SUCCESS:
                return info.market_name.decode(errors="replace").strip() or None
        except (AttributeError, OSError):
            pass
        return None

    def driver_version(self):
        info = _DriverInfo()
        try:
            if self.lib.amdsmi_get_gpu_driver_info(self.dev, ctypes.byref(info)) == AMDSMI_STATUS_SUCCESS:
                for field in (info.driver_full_version, info.driver_version):
                    text = field.decode(errors="replace").strip()
                    if text and text != "N/A":
                        return text
                name = info.driver_name.decode(errors="replace").strip()
                if name:
                    return f"{name} {platform.release().split('-')[0]}"
        except (AttributeError, OSError):
            pass
        return None

    def rocm_version(self):
        """The ROCm release of the toolkit the engine runs on, else AMD SMI's own version."""
        roots = [os.environ.get("BASALT_ROCM_PATH"), os.environ.get("ROCM_PATH"),
                 os.environ.get("THEROCK_ROOT", "") and
                 os.path.join(os.environ["THEROCK_ROOT"], ".venv/lib/python3.12/site-packages/_rocm_sdk_devel"),
                 "/opt/rocm"]
        # the SDK shipped inside this Python environment (site-packages/_rocm_sdk_devel): its version file is the release
        for entry in sys.path:
            if entry:
                roots.append(os.path.join(entry, "_rocm_sdk_devel"))
        for root in roots:
            if not root:
                continue
            path = os.path.join(root, ".info/version")
            if os.path.exists(path):
                try:
                    with open(path, encoding="utf-8") as f:
                        text = f.read().strip().splitlines()[0]
                    if text:
                        return f"ROCm {text}"
                except OSError:
                    pass
        ver = _LibVersion()
        try:
            if self.lib.amdsmi_get_lib_version(ctypes.byref(ver)) == AMDSMI_STATUS_SUCCESS:
                return f"AMD SMI {ver.major}.{ver.minor}.{ver.release}"
        except (AttributeError, OSError):
            pass
        return None

    def _clk(self, kind):
        info = _ClkInfo()
        try:
            if self.lib.amdsmi_get_clock_info(self.dev, ctypes.c_int(kind), ctypes.byref(info)) == AMDSMI_STATUS_SUCCESS:
                return None if info.clk == 0xFFFFFFFF else int(info.clk)
        except (AttributeError, OSError):
            pass
        return None

    def read(self):
        if not self.ok():
            return {}
        out = {}
        act = _EngineUsage()
        try:
            if self.lib.amdsmi_get_gpu_activity(self.dev, ctypes.byref(act)) == AMDSMI_STATUS_SUCCESS:
                out["util"] = None if act.gfx_activity == 0xFFFF else int(act.gfx_activity)
        except (AttributeError, OSError):
            pass
        vr = _VramUsage()
        try:
            if self.lib.amdsmi_get_gpu_vram_usage(self.dev, ctypes.byref(vr)) == AMDSMI_STATUS_SUCCESS:
                out["mem_used"] = int(vr.vram_used) << 20       # the library reports MiB
                out["mem_total"] = int(vr.vram_total) << 20
        except (AttributeError, OSError):
            pass
        temp = ctypes.c_int64(0)
        out["temp"] = None
        for sensor in (AMDSMI_TEMPERATURE_TYPE_EDGE, AMDSMI_TEMPERATURE_TYPE_JUNCTION):
            try:
                if self.lib.amdsmi_get_temp_metric(self.dev, ctypes.c_int(sensor), ctypes.c_int(AMDSMI_TEMP_CURRENT),
                                                   ctypes.byref(temp)) == AMDSMI_STATUS_SUCCESS:
                    out["temp"] = int(temp.value)
                    break
            except (AttributeError, OSError):
                break
        pw = _PowerInfo()
        out["power"] = out["power_limit"] = None
        try:
            # this generation's driver fills the limit and leaves the power unsupported: the members are then
            # either set or left at the library's "unsupported" sentinels
            if self.lib.amdsmi_get_power_info(self.dev, ctypes.byref(pw)) in (AMDSMI_STATUS_SUCCESS, 2):
                # the library reports the average on cards of this generation and the current power on newer ones
                watts = pw.average_socket_power if pw.average_socket_power not in (0, 0xFFFFFFFF) else pw.current_socket_power
                if watts not in (0, 0xFFFFFFFF):
                    out["power"] = float(watts)
                elif pw.socket_power not in (0, 0xFFFFFFFFFFFFFFFF):
                    out["power"] = float(pw.socket_power) / 1_000_000.0
                if pw.power_limit not in (0, 0xFFFFFFFF):
                    out["power_limit"] = float(pw.power_limit) / 1_000_000.0
        except (AttributeError, OSError):
            pass
        out["pcie_gen"] = out["pcie_gen_max"] = out["pcie_width"] = None
        bw = _PcieBandwidth()
        try:
            if self.lib.amdsmi_get_gpu_pci_bandwidth(self.dev, ctypes.byref(bw)) == AMDSMI_STATUS_SUCCESS:
                n, cur = bw.transfer_rate.num_supported, bw.transfer_rate.current
                # num_supported is 0 where the driver reports the link as it runs now and no rate table
                last = n - 1 if 0 < n <= AMDSMI_MAX_NUM_FREQUENCIES else cur
                if cur < AMDSMI_MAX_NUM_FREQUENCIES and bw.transfer_rate.frequency[cur] > 0:
                    out["pcie_gen"] = _pcie_gen(bw.transfer_rate.frequency[cur] / 1e9)
                    out["pcie_width"] = int(bw.lanes[cur])
                if last < AMDSMI_MAX_NUM_FREQUENCIES and bw.transfer_rate.frequency[last] > 0:
                    out["pcie_gen_max"] = _pcie_gen(bw.transfer_rate.frequency[last] / 1e9)
        except (AttributeError, OSError):
            pass
        out["pcie_rx_mb"] = out["pcie_tx_mb"] = None
        sent, received, pkt = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        try:
            if self.lib.amdsmi_get_gpu_pci_throughput(self.dev, ctypes.byref(sent), ctypes.byref(received),
                                                      ctypes.byref(pkt)) == AMDSMI_STATUS_SUCCESS:
                out["pcie_tx_mb"] = sent.value / (1024.0 * 1024.0)
                out["pcie_rx_mb"] = received.value / (1024.0 * 1024.0)
        except (AttributeError, OSError):
            pass
        out["sm_clock"] = self._clk(AMDSMI_CLK_TYPE_SYS)
        out["mem_clock"] = self._clk(AMDSMI_CLK_TYPE_MEM)
        out["throttle"] = ""
        # AMD SMI reports no activity, power draw or clocks for this generation: the card's own kernel nodes have them
        if out.get("util") is None or out.get("power") is None or out.get("sm_clock") is None or \
                out.get("mem_clock") is None:
            node = self._node()
            if node.ok():
                if out.get("util") is None:
                    out["util"] = node.util()
                if out.get("power") is None:
                    out["power"] = node.power()
                if out.get("sm_clock") is None:
                    out["sm_clock"] = node.sm_clock()
                if out.get("mem_clock") is None:
                    out["mem_clock"] = node.mem_clock()
        return out

    def _node(self):
        if not hasattr(self, "_knode"):
            self._knode = _KernelNode(self.bus_id())
        return self._knode


def _pcie_gen(gts):
    """The PCIe generation of a transfer rate in GT/s."""
    if not gts:
        return None
    for limit, gen in ((64.0, 6), (32.0, 5), (16.0, 4), (8.0, 3), (5.0, 2), (2.5, 1)):
        if gts >= limit - 0.01:
            return gen
    return None


def gpu_reader(index=0):
    """The card's readings, from AMD SMI."""
    return _AmdSmi(index)



# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fp:
                for line in fp:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        try:
            with open("/proc/stat", encoding="ascii", errors="replace") as fp:
                f = [int(x) for x in fp.readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError, IndexError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        try:
            with open("/proc/meminfo", encoding="ascii", errors="replace") as fp:
                info = dict(line.split(":", 1) for line in fp if ":" in line)
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError, IndexError):
            return None, None


# ------------------------------------------------------------------------------------------------ the sampler
GPU_KEYS = ("util", "mem_used", "mem_total", "temp", "power", "power_limit", "pcie_gen", "pcie_gen_max", "pcie_width",
            "pcie_rx_mb", "pcie_tx_mb", "sm_clock", "mem_clock", "throttle")
SERIES = ("tok_s", "prefill_tok_s_mean", "disk_read_mb")      # series kept as history
GPU_SERIES = ("util", "power", "temp")         # per-card series kept as history


def _r2(v):
    return round(v, 2) if isinstance(v, float) else v


class Telemetry:
    def __init__(self, extra=None, gpu_indices=None, gpu_factory=gpu_reader):
        """`extra()` returns the server's own speeds, recorded each second. `gpu_indices`: the engine's cards
        (rocm-smi numbering); `gpu_factory(index)` returns a reader with ok(), read(), name() and optionally
        driver_version(), rocm_version()."""
        self.extra = extra
        self.lock = threading.Lock()
        self.now: dict = {"gpus": [], "cpu": None, "cpu_cores": None, "ram_used": None, "ram_total": None, "ram_cached": None,
                          "disk_read_mb": None}       # a sample's keys, before the first sample
        self.hist = {k: collections.deque(maxlen=HISTORY) for k in SERIES}
        self.slot_hist = collections.deque(maxlen=HISTORY)     # per sample: each slot's tok/s
        self.gpus = [(i, g) for i, g in ((i, gpu_factory(i)) for i in dict.fromkeys(gpu_indices or [0])) if g.ok()]
        self.gpu_hist = {i: {k: collections.deque(maxlen=HISTORY) for k in GPU_SERIES} for i, _ in self.gpus}
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        first = self.gpus[0][1] if self.gpus else None
        self.static = {
            "gpus": [{"index": i, "name": g.name(), "bus": g.bus_id() if hasattr(g, "bus_id") else None}
                     for i, g in self.gpus],
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "driver": first.driver_version() if hasattr(first, "driver_version") else None,
            "rocm": first.rocm_version() if hasattr(first, "rocm_version") else None,
        }
        self._disk_prev = None
        self._stopped = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def stop(self) -> None:
        """End the sampling thread; the readings taken so far stay readable."""
        self._stopped.set()

    def stopped(self) -> bool:
        return self._stopped.is_set()

    def _disk(self):
        """Disk read MB/s since the last call; None without psutil or on the first call."""
        if not self.ps:
            return None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None
        if c is None:
            return None
        t = time.monotonic()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes)
        if prev is None or t <= prev[0]:
            return None
        return max(0.0, (c.read_bytes - prev[1]) / (t - prev[0]) / 2**20)

    def sample(self):
        s = {"gpus": []}
        for i, g in self.gpus:
            try:
                r = g.read()
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                r = {}
            s["gpus"].append({"index": i, **{k: r.get(k) for k in GPU_KEYS}})
        s["cpu"] = s["ram_used"] = s["ram_total"] = None
        s["cpu_cores"] = s["ram_cached"] = None
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                s["cpu_cores"] = self.ps.cpu_percent(interval=None, percpu=True)    # by logical processor
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
                s["ram_cached"] = getattr(vm, "cached", None)                         # the page cache (Linux)
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"] = self._disk()
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001
                pass
        return s

    def record(self, s: dict) -> None:
        """Make sample `s` the current reading and add it to the history."""
        with self.lock:
            self.now = s
            for k in SERIES:
                self.hist[k].append(_r2(s.get(k)))
            if "slot_tok_s" in s:
                self.slot_hist.append([_r2(v) for v in s.get("slot_tok_s") or []])
            for g in s["gpus"]:
                h = self.gpu_hist.get(g["index"])
                if h:
                    for k in GPU_SERIES:
                        h[k].append(_r2(g.get(k)))

    def _loop(self):
        while not self._stopped.is_set():
            self.record(self.sample())
            self._stopped.wait(1.0)

    def snapshot(self):
        with self.lock:
            now = {k: v for k, v in self.now.items() if k not in SERIES and k != "slot_tok_s"}
            now["disk_read_mb"] = self.now.get("disk_read_mb")
            hist = {k: list(v) for k, v in self.hist.items()}
            now["disk_hist"] = hist.pop("disk_read_mb")             # the read rate's last 60 s, beside its reading
            # one series per slot, oldest first; a sample from before a slot existed is None
            n = max((len(x) for x in self.slot_hist), default=0)
            hist["slot_tok_s"] = [[x[j] if j < len(x) else None for x in self.slot_hist] for j in range(n)]
            hist["gpus"] = [{"index": i, **{k: list(v) for k, v in h.items()}} for i, h in self.gpu_hist.items()]
            return {"now": now, "history": hist, "static": dict(self.static)}
