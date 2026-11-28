from pxr import Usd, UsdGeom, UsdPhysics
import sys

def inspect(path):
    stage = Usd.Stage.Open(path)
    print("=" * 80, "\n", path, "| up axis:", UsdGeom.GetStageUpAxis(stage),
          "| meters/unit:", UsdGeom.GetStageMetersPerUnit(stage))
    for prim in stage.Traverse():
        t = prim.GetTypeName()
        tags = []
        if prim.HasAPI(UsdPhysics.RigidBodyAPI): tags.append("RIGIDBODY")
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI): tags.append("ARTIC_ROOT")
        if prim.HasAPI(UsdPhysics.CollisionAPI): tags.append("COLLIDER")
        line = f"{str(prim.GetPath()):70s} {t:22s} {' '.join(tags)}"
        if prim.HasAPI(UsdPhysics.MassAPI):
            m = UsdPhysics.MassAPI(prim)
            line += f" mass={m.GetMassAttr().Get()} com={m.GetCenterOfMassAttr().Get()}"
        if t == "Mesh":
            line += f" verts={len(UsdGeom.Mesh(prim).GetPointsAttr().Get())}"
        if "Joint" in t:
            j = UsdPhysics.Joint(prim)
            line += (f"\n      body0={j.GetBody0Rel().GetTargets()} body1={j.GetBody1Rel().GetTargets()}"
                     f"\n      localPos0={j.GetLocalPos0Attr().Get()} localRot0={j.GetLocalRot0Attr().Get()}"
                     f"\n      localPos1={j.GetLocalPos1Attr().Get()} localRot1={j.GetLocalRot1Attr().Get()}")
            for a in ("axis", "lowerLimit", "upperLimit"):
                at = prim.GetAttribute(f"physics:{a}")
                if at: line += f"\n      {a}={at.Get()}"
        print(line)

for p in sys.argv[1:]:
    inspect(p)