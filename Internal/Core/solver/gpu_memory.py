"""Best-effort GPU memory accounting for the Blender process."""

import ctypes as ct
import os
import struct
import sys
from pathlib import Path
from time import monotonic

next_sample = 0.0
last_bytes = None


def process_vram_bytes():
    """Sample on the solver thread at most twice per second."""
    global next_sample, last_bytes
    now = monotonic()

    if now >= next_sample:
        next_sample = now + 0.5
        last_bytes = None
        if sys.platform == "win32":
            value = v_ram_windows(os.getpid())
        elif sys.platform == "darwin":
            value = v_ram_mac()
        elif sys.platform == "linux":
            value = v_ram_linux(os.getpid())
        else:
            return None

        if isinstance(value, int) and value >= 0:
            last_bytes = value

    return last_bytes


def v_ram_windows(pid):
    if ct.sizeof(ct.c_void_p) != 8:
        return None

    pdh = ct.WinDLL("pdh")
    query = ct.c_void_p()
    counter = ct.c_void_p()

    if pdh.PdhOpenQueryW(None, 0, ct.byref(query)):
        return None

    try:
        path = r"\GPU Process Memory(*)\Dedicated Usage"

        if pdh.PdhAddEnglishCounterW(query, path, 0, ct.byref(counter)):
            return None
        if pdh.PdhCollectQueryData(query):
            return None

        size = ct.c_uint32()
        count = ct.c_uint32()
        read = pdh.PdhGetFormattedCounterArrayW
        large = 0x400  # PDH_FMT_LARGE
        status = read(counter, large, ct.byref(size), ct.byref(count), None)

        if status & 0xFFFFFFFF != 0x800007D2:
            return None

        buffer = ct.create_string_buffer(size.value)

        if read(counter, large, ct.byref(size), ct.byref(count), buffer):
            return None

        item = struct.Struct("<QI4xq")
        records = memoryview(buffer)[: count.value * item.size]
        prefix = f"pid_{pid}_"
        values = [
            usage
            for name, status, usage in item.iter_unpack(records)
            if status in (0, 1) and name and ct.wstring_at(name).startswith(prefix)
        ]

        return sum(values) if values else None
    finally:
        pdh.PdhCloseQuery(query)


def v_ram_mac():
    metal = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
    objc = ct.CDLL("/usr/lib/libobjc.A.dylib")
    metal.MTLCreateSystemDefaultDevice.restype = ct.c_void_p
    objc.sel_registerName.restype = ct.c_void_p
    objc.object_getClass.argtypes = [ct.c_void_p]
    objc.object_getClass.restype = ct.c_void_p
    supports = objc.class_respondsToSelector
    supports.argtypes = [ct.c_void_p, ct.c_void_p]
    supports.restype = ct.c_bool
    send = objc.objc_msgSend
    send.argtypes = [ct.c_void_p, ct.c_void_p]
    send.restype = ct.c_size_t
    device = metal.MTLCreateSystemDefaultDevice()

    if not device:
        return None

    try:
        selector = objc.sel_registerName(b"currentAllocatedSize")
        if not supports(objc.object_getClass(device), selector):
            return None
        return send(device, selector)
    finally:
        send.restype = None
        send(device, objc.sel_registerName(b"release"))


def v_ram_linux(pid):
    values = []

    for reader in (drm_bytes, lambda: nvidia_bytes(pid)):
        try:
            value = reader()
        except (OSError, AttributeError, ValueError, IndexError, KeyError):
            continue

        if value is not None:
            values.append(value)

    return sum(values) if values else None


def drm_bytes():
    clients = {}
    for path in Path("/proc/self/fdinfo").iterdir():
        try:
            if not os.readlink("/proc/self/fd/" + path.name).startswith("/dev/dri/"):
                continue
            lines = path.read_text().splitlines()
        except OSError:
            continue

        fields = dict(line.split(":", 1) for line in lines if line.startswith("drm-"))
        client = fields.get("drm-client-id")

        if not client or "nvidia" in fields.get("drm-driver", ""):
            continue

        device = fields.get("drm-pdev", fields.get("drm-driver"))

        for key, value in fields.items():
            region = key.removeprefix("drm-memory-").removeprefix("drm-resident-")

            if not region.startswith(("vram", "local", "lmem")):
                continue

            parts = value.split()
            scale = {"B": 1, "KiB": 1024, "MiB": 1024**2}
            size = int(parts[0]) * (scale[parts[1]] if len(parts) > 1 else 1)
            clients[device, client, region] = size

    return sum(clients.values()) if clients else None


def nvidia_bytes(pid):
    process = struct.Struct("@IQII")
    lib = ct.CDLL("libnvidia-ml.so.1")

    if lib.nvmlInit_v2():
        return None

    try:
        devices = ct.c_uint()

        if lib.nvmlDeviceGetCount_v2(ct.byref(devices)):
            return None

        values = []

        for index in range(devices.value):
            device = ct.c_void_p()

            if lib.nvmlDeviceGetHandleByIndex_v2(index, ct.byref(device)):
                continue

            matches = []

            for query in (
                lib.nvmlDeviceGetGraphicsRunningProcesses_v3,
                lib.nvmlDeviceGetComputeRunningProcesses_v3,
            ):
                count = ct.c_uint()

                if query(device, ct.byref(count), None) != 7:
                    continue

                count.value += 4
                rows = ct.create_string_buffer(process.size * count.value)

                if not query(device, ct.byref(count), rows):
                    records = memoryview(rows)[: count.value * process.size]
                    matches.extend(
                        used
                        for row_pid, used, _, _ in process.iter_unpack(records)
                        if row_pid == pid and used != 2**64 - 1
                    )

            if matches:
                values.append(max(matches))

        return sum(values) if values else None
    finally:
        lib.nvmlShutdown()
