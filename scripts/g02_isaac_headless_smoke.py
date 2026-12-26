#!/usr/bin/env python3
"""G0-2 Headless Isaac Sim 5.1.0 smoke test on Driver 570.181 (no host /tmp mount, HC-3 caches).

Creates a simple 3D scene (ground plane, colored dynamic cube, sphere, dome light, camera),
steps physics, renders via Vulkan/RTX headless pipeline, and saves a small (<1MB) PNG.
"""

import argparse
import os
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="/scratch/embodied/runs/phase0_g02_isaac.png",
        help="Output PNG path",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    t0 = time.monotonic()
    print(f"[G0-2 Isaac] Starting SimulationApp headless ({args.width}x{args.height})...", flush=True)

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({
        "headless": True,
        "width": args.width,
        "height": args.height,
        "renderer": "RayTracedLighting",
    })

    try:
        import numpy as np
        from PIL import Image
        import omni.usd
        from pxr import Gf, UsdLux
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid, VisualSphere
        from isaacsim.sensors.camera import Camera
        import isaacsim.core.utils.numpy.rotations as rot_utils

        world = World(stage_units_in_meters=1.0)
        world.scene.add_default_ground_plane()

        # Add bright dome light so colors are crisp and unmistakable
        stage = omni.usd.get_context().get_stage()
        dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome.CreateIntensityAttr(1200.0)

        # Add a red dynamic cube and blue sphere
        world.scene.add(
            DynamicCuboid(
                prim_path="/World/RedCube",
                name="red_cube",
                position=np.array([0.0, 0.0, 0.8]),
                scale=np.array([0.5, 0.5, 0.5]),
                color=np.array([0.9, 0.15, 0.15]),
            )
        )
        world.scene.add(
            VisualSphere(
                prim_path="/World/BlueSphere",
                name="blue_sphere",
                position=np.array([0.7, -0.4, 0.35]),
                radius=0.25,
                color=np.array([0.1, 0.45, 0.95]),
            )
        )

        camera = Camera(
            prim_path="/World/SmokeCamera",
            position=np.array([2.2, 1.8, 1.35]),
            frequency=30,
            resolution=(args.width, args.height),
            orientation=rot_utils.euler_angles_to_quats(np.array([0.0, 22.0, -142.0]), degrees=True),
        )

        world.reset()
        camera.initialize()

        rgba = None
        for step in range(args.steps):
            world.step(render=True)
            if step >= args.steps - 5:
                frame = camera.get_rgba()
                if frame is not None and frame.size > 0:
                    rgba = frame

        if rgba is None:
            print("[G0-2 Isaac] ERROR: camera.get_rgba() returned empty/None.", file=sys.stderr)
            return 1

        rgb = rgba[:, :, :3].astype(np.uint8)
        std_val = float(rgb.std())
        mean_val = float(rgb.mean())
        print(
            f"[G0-2 Isaac] Captured frame shape={rgb.shape} mean={mean_val:.2f} std={std_val:.2f}",
            flush=True,
        )
        if std_val < 2.0:
            print("[G0-2 Isaac] ERROR: rendered frame is flat/blank.", file=sys.stderr)
            return 1

        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        Image.fromarray(rgb).save(args.out, format="PNG", optimize=True)
        fsize = os.path.getsize(args.out)
        elapsed = time.monotonic() - t0
        print(
            f"[G0-2 Isaac] PASS: saved {args.out} ({fsize} bytes) in {elapsed:.1f}s",
            flush=True,
        )
        return 0
    finally:
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
