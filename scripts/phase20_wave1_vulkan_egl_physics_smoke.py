"""Phase 20 Wave 1 Colab T4 smoke: real Vulkan C-API, CUDA, and MuJoCo EGL physics/render closed-loop.

Self-contained script executed directly on a headless Colab GPU runtime via `pr_script`.
Emits a single `__SMOKE_REPORT_JSON__:<json>` line captured into `pr_script_report.json`
and exits non-zero if any zero-trust verification gate fails.
"""

from __future__ import annotations

import ctypes
import json
import os
import pathlib
import struct
import subprocess
import sys
import time
from typing import Any

PHASE20_TRAIN_SEED_MAX_EXCLUSIVE: int = 8000
PHASE20_BLIND_SEED_MIN_INCLUSIVE: int = 9000
PRE_UNASSIGN_DRAIN_S: float = 35.0

TRAIN_SEEDS_P20: tuple[int, ...] = tuple(range(6000, 6064))
VAL_SEEDS_P20: tuple[int, ...] = tuple(range(7000, 7016))
BLIND_SEEDS_P20: tuple[int, ...] = tuple(range(9000, 9024))

VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_SUCCESS = 0
VK_DEVICE_TYPE_MAP = {
    0: "OTHER",
    1: "INTEGRATED_GPU",
    2: "DISCRETE_GPU",
    3: "VIRTUAL_GPU",
    4: "CPU",
}

MUJOCO_SMOKE_XML = """
<mujoco model="phase20_wave1_smoke">
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="cam0" pos="0 -1.8 1.0" xyaxes="1 0 0 0 0.45 0.89"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.2 0.25 0.3 1"/>
    <body name="box_body" pos="0 0 0.6">
      <freejoint/>
      <geom name="box_geom" type="box" size="0.15 0.15 0.15" rgba="0.85 0.2 0.15 1" mass="1.0"/>
    </body>
    <body name="sphere_body" pos="0.35 0.1 0.45">
      <freejoint/>
      <geom name="sphere_geom" type="sphere" size="0.12" rgba="0.15 0.75 0.25 1" mass="0.5"/>
    </body>
  </worldbody>
</mujoco>
"""


class VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32),
        ("pNext", ctypes.c_void_p),
        ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.c_void_p),
        ("enabledLayerCount", ctypes.c_uint32),
        ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32),
        ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]


def _ensure_icd_manifests() -> dict[str, Any]:
    egl_payload = {
        "file_format_version": "1.0.0",
        "ICD": {"library_path": "libEGL_nvidia.so.0"},
    }
    vk_payload = {
        "file_format_version": "1.0.0",
        "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"},
    }
    info: dict[str, Any] = {}

    for label, sys_path, fallback_path, env_key, payload in [
        (
            "egl_icd",
            pathlib.Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"),
            pathlib.Path("/tmp/phase20_10_nvidia_egl.json"),
            "__EGL_VENDOR_LIBRARY_FILENAMES",
            egl_payload,
        ),
        (
            "vulkan_icd",
            pathlib.Path("/usr/share/vulkan/icd.d/nvidia_icd.json"),
            pathlib.Path("/tmp/phase20_nvidia_icd.json"),
            "VK_ICD_FILENAMES",
            vk_payload,
        ),
    ]:
        if sys_path.exists():
            info[label] = str(sys_path)
            continue
        try:
            sys_path.parent.mkdir(parents=True, exist_ok=True)
            sys_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            info[label] = str(sys_path)
        except OSError:
            fallback_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.environ.setdefault(env_key, str(fallback_path))
            info[label] = str(fallback_path)

    return info


def _probe_vulkan_c_api() -> dict[str, Any]:
    result: dict[str, Any] = {
        "vulkan_detected": False,
        "vulkan_devices": [],
        "error": None,
    }
    try:
        lib = ctypes.CDLL("libvulkan.so.1")
    except OSError as exc:
        result["error"] = f"libvulkan load failed: {exc}"
        return result

    lib.vkCreateInstance.argtypes = [
        ctypes.POINTER(VkInstanceCreateInfo),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.vkCreateInstance.restype = ctypes.c_int32
    lib.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vkDestroyInstance.restype = None
    lib.vkEnumeratePhysicalDevices.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.vkEnumeratePhysicalDevices.restype = ctypes.c_int32
    lib.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.vkGetPhysicalDeviceProperties.restype = None

    create_info = VkInstanceCreateInfo(sType=VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO)
    instance = ctypes.c_void_p()
    rc = lib.vkCreateInstance(ctypes.byref(create_info), None, ctypes.byref(instance))
    if rc != VK_SUCCESS or not instance.value:
        result["error"] = f"vkCreateInstance failed with VkResult={rc}"
        return result

    try:
        count = ctypes.c_uint32(0)
        rc = lib.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if rc != VK_SUCCESS or count.value == 0:
            result["error"] = f"vkEnumeratePhysicalDevices count failed: rc={rc}, count={count.value}"
            return result

        devices_arr = (ctypes.c_void_p * count.value)()
        rc = lib.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices_arr)
        if rc != VK_SUCCESS:
            result["error"] = f"vkEnumeratePhysicalDevices fetch failed: rc={rc}"
            return result

        devices: list[dict[str, Any]] = []
        for idx in range(count.value):
            prop_buf = ctypes.create_string_buffer(4096)
            lib.vkGetPhysicalDeviceProperties(devices_arr[idx], prop_buf)
            raw = prop_buf.raw
            api_ver, drv_ver, vendor_id, device_id, dev_type = struct.unpack_from("<5I", raw, 0)
            dev_name = raw[20:276].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            api_major = (api_ver >> 22) & 0x7F
            api_minor = (api_ver >> 12) & 0x3FF
            api_patch = api_ver & 0xFFF
            devices.append(
                {
                    "device_name": dev_name,
                    "device_type": VK_DEVICE_TYPE_MAP.get(dev_type, f"UNKNOWN_{dev_type}"),
                    "api_version": f"{api_major}.{api_minor}.{api_patch}",
                    "driver_version": int(drv_ver),
                    "vendor_id": hex(vendor_id),
                    "device_id": hex(device_id),
                }
            )

        result["vulkan_devices"] = devices
        result["vulkan_detected"] = len(devices) > 0
        return result
    finally:
        lib.vkDestroyInstance(instance, None)


def _probe_cuda() -> dict[str, Any]:
    try:
        import torch

        avail = bool(torch.cuda.is_available())
        if not avail:
            return {"cuda_available": False, "error": "torch.cuda.is_available() is False"}
        dev_name = torch.cuda.get_device_name(0)
        a = torch.randn((256, 256), device="cuda", dtype=torch.float32)
        b = torch.randn((256, 256), device="cuda", dtype=torch.float32)
        c = a @ b
        torch.cuda.synchronize()
        norm_val = float(c.norm().item())
        return {
            "cuda_available": True,
            "device_name": dev_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "matmul_norm": round(norm_val, 4),
            "matmul_finite": bool(torch.isfinite(c).all().item()),
        }
    except Exception as exc:
        return {"cuda_available": False, "error": str(exc)}


def _probe_mujoco_egl_closed_loop() -> dict[str, Any]:
    os.environ["MUJOCO_GL"] = "egl"
    installed_now = False
    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "mujoco"],
            check=True,
        )
        installed_now = True
        import mujoco  # type: ignore[import-not-found]

    import numpy as np

    model = mujoco.MjModel.from_xml_string(MUJOCO_SMOKE_XML)
    data = mujoco.MjData(model)

    steps = 20
    for _ in range(steps):
        mujoco.mj_step(model, data)
        assert np.all(data.xfrc_applied == 0.0), "Non-zero external force violation!"
        assert np.all(np.isfinite(data.qpos)), "Non-finite qpos detected!"
        assert np.all(np.isfinite(data.qvel)), "Non-finite qvel detected!"

    renderer = mujoco.Renderer(model, height=64, width=64)
    try:
        renderer.update_scene(data, camera="cam0")
        frame = renderer.render()
    finally:
        renderer.close()

    frame_arr = np.asarray(frame)
    render_mean = float(frame_arr.mean())
    render_std = float(frame_arr.std())
    render_max = int(frame_arr.max())
    closed_loop_ok = (
        frame_arr.shape == (64, 64, 3)
        and render_max > 0
        and render_std > 1.0
    )

    return {
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "mujoco_installed_on_fly": installed_now,
        "mujoco_gl": os.environ.get("MUJOCO_GL", ""),
        "physics_steps": steps,
        "xfrc_zero_verified": True,
        "qpos_z_box_end": round(float(data.qpos[2]), 6),
        "render_shape": list(frame_arr.shape),
        "render_mean": round(render_mean, 4),
        "render_std": round(render_std, 4),
        "render_max": render_max,
        "mujoco_egl_closed_loop_ok": bool(closed_loop_ok),
    }


def _check_phase20_firewall() -> dict[str, Any]:
    train_set = set(TRAIN_SEEDS_P20)
    val_set = set(VAL_SEEDS_P20)
    blind_set = set(BLIND_SEEDS_P20)
    ok = (
        max(train_set) < PHASE20_TRAIN_SEED_MAX_EXCLUSIVE
        and max(val_set) < PHASE20_TRAIN_SEED_MAX_EXCLUSIVE
        and min(blind_set) >= PHASE20_BLIND_SEED_MIN_INCLUSIVE
        and not (train_set & val_set)
        and not (train_set & blind_set)
        and not (val_set & blind_set)
        and PRE_UNASSIGN_DRAIN_S >= 35.0
    )
    return {
        "firewall_ok": bool(ok),
        "train_range": [min(train_set), max(train_set)],
        "val_range": [min(val_set), max(val_set)],
        "blind_range": [min(blind_set), max(blind_set)],
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
    }


def main() -> int:
    t0 = time.monotonic()
    icd_info = _ensure_icd_manifests()
    firewall = _check_phase20_firewall()
    vulkan = _probe_vulkan_c_api()
    cuda = _probe_cuda()
    try:
        mujoco_res = _probe_mujoco_egl_closed_loop()
    except Exception as exc:
        mujoco_res = {"mujoco_egl_closed_loop_ok": False, "error": str(exc)}

    all_gates_passed = bool(
        firewall.get("firewall_ok")
        and vulkan.get("vulkan_detected")
        and cuda.get("cuda_available")
        and cuda.get("matmul_finite")
        and mujoco_res.get("mujoco_egl_closed_loop_ok")
    )

    report = {
        "phase": "phase20_wave1_smoke",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "icd_manifests": icd_info,
        "seed_firewall": firewall,
        "vulkan_detected": bool(vulkan.get("vulkan_detected")),
        "vulkan": vulkan,
        "cuda": cuda,
        "mujoco_egl": mujoco_res,
        "all_gates_passed": all_gates_passed,
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if all_gates_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
