# Set headless rendering backend (use 'egl' for GPU or 'osmesa' for CPU if no display is attached)

import mujoco
import numpy as np
import imageio.v2 as imageio
from robot.srb_capture_env import CaptureEnv


def make_camera(lookat, distance, azimuth, elevation):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def simulate_and_render(
    output_path: str = "srb_capture_dual_view3_smooth_20.mp4",
    seed: int = 42,
    width: int = 640,
    height: int = 480,
):
    env = CaptureEnv(difficulty=1.0, seed=seed)
    obs, info = env.reset(seed=seed)

    renderer = mujoco.Renderer(env.m, height=height, width=width)

    # 1. Top-down view (full workspace overview)
    cam_top = make_camera(
        lookat=[0.75, 0.0, 0.0],
        distance=15,
        azimuth=90.0,
        elevation=-90.0,
    )

    # 2. Angled side/3D view (tracks the platform to show robot height, box & capsule geometry)
    cam_side = make_camera(
        lookat=[0.25, 0.0, 0.0],
        distance=1.8,
        azimuth=135.0,   # Front-right angled perspective
        elevation=-22.0, # Low side angle to see the 3D thickness of the platform and arms
    )

    fps = int(round(1.0 / (env.SUB * env.m.opt.timestep)))
    frames = []
    done = False
    total_reward = 0.0

    def render_dual_frame():
        # Update side camera lookat to follow the platform's (x, y) position
        cam_side.lookat[:2] = env.d.qpos[0:2]

        renderer.update_scene(env.d, camera=cam_top)
        top_img = renderer.render()

        renderer.update_scene(env.d, camera=cam_side)
        side_img = renderer.render()

        # Stack top-down view (left) and side view (right) side-by-side
        return np.hstack([top_img, side_img])

    frames.append(render_dual_frame())

    while not done:
        action = env.action_space.sample()
        """action[0] = 1
        action[1] = 0
        action[2] = 0
        action[3] = 0
        action[4] = 0
        action[5] = 0
        action[6] = 0"""
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        frames.append(render_dual_frame())

    renderer.close()

    imageio.mimsave(output_path, frames, fps=fps)
    print(f"Saved {len(frames)} frames ({len(frames)/fps:.1f}s) to '{output_path}'")
    print(f"Episode finished | Total Reward: {total_reward:.2f} | Info: {info}")


if __name__ == "__main__":
    simulate_and_render()