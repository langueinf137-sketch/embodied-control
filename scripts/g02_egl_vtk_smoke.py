#!/usr/bin/env python3
"""G0-2 EGL offscreen GPU rendering smoke test (VTK EGL / OpenGL) for non-Isaac containers."""

import argparse
import os
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="/scratch/embodied/runs/phase0_g02_egl.png",
        help="Output PNG path",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()

    t0 = time.monotonic()
    import numpy as np
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    ren = vtk.vtkRenderer()
    ren.SetBackground(0.12, 0.16, 0.22)

    # Create a red cube + blue sphere on a grey floor
    cube = vtk.vtkCubeSource()
    cube.SetXLength(0.8)
    cube.SetYLength(0.8)
    cube.SetZLength(0.8)
    cube_mapper = vtk.vtkPolyDataMapper()
    cube_mapper.SetInputConnection(cube.GetOutputPort())
    cube_actor = vtk.vtkActor()
    cube_actor.SetMapper(cube_mapper)
    cube_actor.GetProperty().SetColor(0.9, 0.2, 0.2)
    cube_actor.SetPosition(-0.5, 0.4, 0.0)
    ren.AddActor(cube_actor)

    sphere = vtk.vtkSphereSource()
    sphere.SetRadius(0.45)
    sphere.SetThetaResolution(48)
    sphere.SetPhiResolution(48)
    sphere_mapper = vtk.vtkPolyDataMapper()
    sphere_mapper.SetInputConnection(sphere.GetOutputPort())
    sphere_actor = vtk.vtkActor()
    sphere_actor.SetMapper(sphere_mapper)
    sphere_actor.GetProperty().SetColor(0.15, 0.55, 0.95)
    sphere_actor.SetPosition(0.7, 0.45, 0.2)
    ren.AddActor(sphere_actor)

    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(-2.5, 0.0, -2.5)
    plane.SetPoint1(2.5, 0.0, -2.5)
    plane.SetPoint2(-2.5, 0.0, 2.5)
    plane_mapper = vtk.vtkPolyDataMapper()
    plane_mapper.SetInputConnection(plane.GetOutputPort())
    plane_actor = vtk.vtkActor()
    plane_actor.SetMapper(plane_mapper)
    plane_actor.GetProperty().SetColor(0.42, 0.46, 0.52)
    ren.AddActor(plane_actor)

    cam = ren.GetActiveCamera()
    cam.SetPosition(2.6, 2.0, 3.0)
    cam.SetFocalPoint(0.1, 0.35, 0.0)
    cam.SetViewUp(0.0, 1.0, 0.0)

    win = vtk.vtkEGLRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetSize(args.width, args.height)
    win.AddRenderer(ren)
    win.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(win)
    w2i.Update()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(args.out)
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.Write()

    img_data = w2i.GetOutput()
    dims = img_data.GetDimensions()
    arr = vtk_to_numpy(img_data.GetPointData().GetScalars()).reshape(dims[1], dims[0], -1)
    std_val = float(arr.std())
    fsize = os.path.getsize(args.out)
    print(
        f"[G0-2 EGL] PASS: window={type(win).__name__} shape={arr.shape} "
        f"std={std_val:.2f} bytes={fsize} elapsed={time.monotonic()-t0:.2f}s out={args.out}",
        flush=True,
    )
    if fsize < 1024 or std_val < 2.0:
        print("[G0-2 EGL] ERROR: invalid rendered image.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
