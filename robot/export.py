# export_usd.py
import os
import numpy as np
from pxr import Usd, UsdGeom, Gf

os.makedirs("meshes", exist_ok=True)

def m4(x):
    return np.array(x).T  # Gf is row-vector convention -> column-vector

def export(path, body_of_mesh):
    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    for prim in stage.Traverse():
        if prim.GetTypeName() != "Mesh":
            continue
        body = body_of_mesh(prim)
        Tm = m4(cache.GetLocalToWorldTransform(prim))
        Tb = m4(cache.GetLocalToWorldTransform(body))
        T = np.linalg.inv(Tb) @ Tm
        mesh = UsdGeom.Mesh(prim)
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        pts = (T[:3, :3] @ pts.T).T + T[:3, 3]
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        faces, k = [], 0
        for c in counts:
            for i in range(1, c - 1):
                faces.append((idx[k], idx[k + i], idx[k + i + 1]))
            k += c
        name = f"meshes/{body.GetName()}_{prim.GetName()}.obj"
        with open(name, "w") as f:
            for p in pts:
                f.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            for a, b, c in faces:
                f.write(f"f {a+1} {b+1} {c+1}\n")
        print(f"{name}: {len(pts)} verts, bbox min={pts.min(0).round(3)}, max={pts.max(0).round(3)}")

def frame(stage, path):
    cache = UsdGeom.XformCache()
    p = stage.GetPrimAtPath(path)
    T = m4(cache.GetLocalToWorldTransform(p))
    q = Gf.Matrix4d(T.T).ExtractRotationQuat()
    print(f"{path}: pos={T[:3,3].round(5)}  quat(w,x,y,z)={q.GetReal():.5f},{tuple(round(v,5) for v in q.GetImaginary())}")

# platform: mesh body is its parent Xform
P = r"D:\Space Robotics\robot\floating_platform.usdc"
export(P, lambda pr: pr.GetParent() if pr.GetParent().GetName() != pr.GetName() else pr.GetParent())
st = Usd.Stage.Open(P)
for n in ["left_arm_mount", "right_arm_mount"] + [f"thruster_{i}_link" for i in range(1, 9)]:
    frame(st, f"/root/base_link/{n}")

# arms
A = r"D:\Space Robotics\robot\levion_arms.usdc"
export(A, lambda pr: pr.GetParent())