import numpy as np

ARM_YAW = 45.0
F = lambda v: " ".join(f"{x:.6f}" for x in v)

def rot_z(deg, v):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a)
    return np.array([c*v[0]-s*v[1], s*v[0]+c*v[1], v[2]])

def quat_z(deg):
    a = np.radians(deg) / 2
    return [np.cos(a), 0, 0, np.sin(a)]

arms = {
    "left":  dict(base=(0.26, -0.005, 0.3975), yaw=0.0,   shoulder=(-89.4, 89.4), elbow=(-149.25, -20.55)),
    "right": dict(base=(0.0,  -0.265, 0.3975), yaw=-90.0, shoulder=(-89.4, 89.4), elbow=(20.55, 149.25)),
}

assets, bodies, acts = [], [], []
for side, a in arms.items():
    p0 = rot_z(ARM_YAW, a["base"]); tot = ARM_YAW + a["yaw"]
    for l in (0, 1, 2):
        assets.append(f'<mesh name="{side}_link{l}" file="{side}_link{l}_link{l}.obj"/>')
    p1 = p0 + np.array([0, 0, 0.0439])
    bodies.append(f'''
      <geom type="mesh" mesh="{side}_link0" pos="{F(p0)}" quat="{F(quat_z(tot))}" contype="0" conaffinity="0" rgba="0.1 0.1 0.1 1"/>
      <body name="{side}_l1" pos="{F(p1)}" quat="{F(quat_z(tot))}">
        <joint name="{side}_sh" type="hinge" axis="0 0 1" range="{a['shoulder'][0]} {a['shoulder'][1]}"/>
        <geom type="mesh" mesh="{side}_link1" mass="0.75" contype="2" conaffinity="0" rgba="0.2 0.2 0.25 1"/>
        <body name="{side}_l2" pos="0.32 0 0.04685">
          <joint name="{side}_el" type="hinge" axis="0 0 1" range="{a['elbow'][0]} {a['elbow'][1]}"/>
          <geom type="mesh" mesh="{side}_link2" mass="0.25" contype="2" conaffinity="0" rgba="0.3 0.3 0.35 1"/>
          <site name="{side}_tip" pos="0.36 0 0" size="0.01"/>
        </body>
      </body>''')
    for j, r in (("sh", a["shoulder"]), ("el", a["elbow"])):
        acts.append(f'<position joint="{side}_{j}" kp="400" kv="80" forcerange="-15 15" ctrlrange="{np.radians(r[0]):.5f} {np.radians(r[1]):.5f}"/>')

xml = f'''<mujoco model="capture2d">
  <compiler meshdir="meshes" angle="degree"/>
  <option timestep="0.002" gravity="0 0 0" integrator="implicitfast"/>
  <default>
    <geom friction="0.5 0.01 0.01" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </default>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <mesh name="base" file="base_link_base_link.obj"/>
    <mesh name="wheel" file="reaction_wheel_reaction_wheel.obj"/>
    {chr(10).join("    " + s for s in assets)}
    <texture name="grid" type="2d" builtin="checker" rgb1=".25 .3 .4" rgb2=".15 .2 .3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="12 12"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <body name="platform">
      <joint name="px" type="slide" axis="1 0 0"/>
      <joint name="py" type="slide" axis="0 1 0"/>
      <joint name="pyaw" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0.3" mass="25" diaginertia="1.2 1.2 0.67"/>
      <geom type="mesh" mesh="base" contype="0" conaffinity="0" rgba="0.7 0.7 0.75 1"/>
      <geom type="box" pos="0 0 0.3275" size="0.2 0.2 0.3275" contype="1" conaffinity="1" rgba="1 0 0 0"/>
      <body name="wheel" pos="0 0 0.3375">
        <joint name="rw" type="hinge" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="2" diaginertia="0.005 0.005 0.01"/>
        <geom type="mesh" mesh="wheel" contype="0" conaffinity="0" rgba="0.9 0.5 0.1 1"/>
      </body>
      {"".join(bodies)}
    </body>
    <body name="target" pos="0 0 0.45">
      <joint name="tx" type="slide" axis="1 0 0"/>
      <joint name="ty" type="slide" axis="0 1 0"/>
      <joint name="tyaw" type="hinge" axis="0 0 1"/>
      <geom name="tgeom" type="box" size="0.15 0.15 0.1" mass="5" contype="1" conaffinity="2" rgba="0.2 0.7 0.3 1"/>
    </body>
    <geom type="plane" pos="0 0 -0.1" size="30 30 0.1" material="grid" contype="0" conaffinity="0"/>
  </worldbody>
  <actuator>
    {chr(10).join("    " + s for s in acts)}
    <motor joint="rw" ctrlrange="-0.05 0.05"/>
  </actuator>
</mujoco>'''
open("capture.xml", "w").write(xml)
print("wrote capture.xml")