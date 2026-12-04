import argparse, json, os
import numpy as np, pandas as pd, mujoco
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from srb_capture_env import CaptureEnv

METRICS = ["time", "peak_force", "contact_speed", "push", "rot", "final_rel_v", "final_rel_w"]


def load_policy(run_dir, tag="best", device="cpu"):
    model = PPO.load(os.path.join(run_dir, f"{tag}_model.zip"), device=device)
    vn = VecNormalize.load(os.path.join(run_dir, f"{tag}_vecnorm.pkl"), DummyVecEnv([CaptureEnv]))
    vn.training, vn.norm_reward = False, False
    return model, vn


def run_episode(model, vn, env, seed, on_step=None):
    obs, _ = env.reset(seed=seed)
    ret, n, info = 0.0, 0, {}
    if on_step: on_step(env, 0, 0.0, {})
    while True:
        act, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
        obs, r, term, trunc, info = env.step(act)
        ret += r; n += 1
        if on_step: on_step(env, n, ret, info)
        if term or trunc: break
    if info["success"]: outcome = "success"
    elif term and info["peak_force"] > env.F_LIM: outcome = "too_hard"
    elif term: outcome = "lost"
    else: outcome = "timeout"
    row = dict(seed=seed, outcome=outcome, success=int(info["success"]), ret=ret, steps=n)
    for m in METRICS:
        row[m] = np.nan if info.get(m) is None else float(info[m])
    return row, info, n


def evaluate_policy(model, vn, n, difficulty, seed0, env=None):
    env = env or CaptureEnv(difficulty=difficulty)
    env.difficulty = difficulty
    rows = []
    for i in range(n):
        row, _, _ = run_episode(model, vn, env, seed0 + i)
        row["difficulty"] = difficulty
        rows.append(row)
    return pd.DataFrame(rows)


def wilson(k, n, z=1.96):
    if n == 0: return 0.0, 0.0
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def summarize(df):
    n, k = len(df), int(df.success.sum())
    lo, hi = wilson(k, n)
    s = df[df.success == 1]
    out = dict(n=n, success_rate=k / n, ci95=[lo, hi], mean_return=float(df.ret.mean()),
               outcomes=df.outcome.value_counts().to_dict(), peak_force_all_mean=float(df.peak_force.mean()))
    for m in METRICS:
        out[m + "_succ_mean"] = float(s[m].mean()) if len(s) else None
        out[m + "_succ_std"] = float(s[m].std()) if len(s) > 1 else None
    return out


def record_video(model, vn, path, difficulty=1.0, seeds=range(50000, 50006), width=1280, height=720, fps=20):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    env = CaptureEnv(difficulty=difficulty)
    renderer = mujoco.Renderer(env.m, height=height, width=width)
    cam = mujoco.MjvCamera(); mujoco.mjv_defaultFreeCamera(env.m, cam)
    cam.azimuth, cam.elevation = 90, -55
    tid = env.m.body("target").id
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8)
    state = {"label": "", "seed": 0}

    def grab(env, n, ret, info):
        p, t = env.d.xpos[env.pid], env.d.xpos[tid]
        cam.lookat[:] = [(p[0] + t[0]) / 2, (p[1] + t[1]) / 2, 0.4]
        cam.distance = max(3.0, 1.2 * float(np.linalg.norm((t - p)[:2])) + 2.0)
        renderer.update_scene(env.d, camera=cam)
        img = Image.fromarray(renderer.render()); dr = ImageDraw.Draw(img)
        lines = [f"seed {state['seed']}  t = {n * env.SUB * env.m.opt.timestep:5.1f} s  return = {ret:7.1f}",
                 f"contact L/R: {int(env.cl)}/{int(env.cr)}   rel v = {info.get('final_rel_v', float('nan')):.3f} m/s"
                 f"   peak force = {env.peak:.1f} N", state["label"],
                 f"   mean relative approach = {info.get('rel_appraoch_clip_mean', float('nan')):.3f} m/s     bearing = {info.get('bearing', float('nan')):.3f} rad",
                 f"   d = {info.get('d', float('nan')):.3f}, d_3rd = {info.get('d3', float('nan')):.3f}, dist={info.get('dist', float('nan')):.3f}"]
        for i, txt in enumerate(lines):
            dr.text((20, 20 + 24 * i), txt, fill=(255, 255, 255))
        writer.append_data(np.asarray(img))

    for sd in seeds:
        state["seed"], state["label"] = sd, ""
        row, info, n = run_episode(model, vn, env, sd, on_step=grab)
        state["label"] = f"OUTCOME: {row['outcome'].upper()}"
        for _ in range(fps):
            grab(env, n, row["ret"], info)
    writer.close(); renderer.close()


def plot_eval(res, path):
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    ds = sorted(res)
    sr = [res[d].success.mean() for d in ds]
    err = [[sr[i] - wilson(int(res[d].success.sum()), len(res[d]))[0] for i, d in enumerate(ds)],
           [wilson(int(res[d].success.sum()), len(res[d]))[1] - sr[i] for i, d in enumerate(ds)]]
    err = np.maximum(np.array(err), 0.0)
    ax[0].bar([str(d) for d in ds], sr, yerr=err, capsize=4)
    ax[0].set(title="Success rate vs difficulty (95% CI)", ylim=(0, 1.05), xlabel="difficulty")
    top = res[ds[-1]]
    for a, col, ttl in zip(ax[1:], ["time", "peak_force", "contact_speed"],
                           ["Time to capture [s] (successes)", "Peak contact force [N] (all)", "Rel. speed at 1st contact [m/s] (all)"]):
        data = top[top.success == 1][col] if col == "time" else top[col]
        a.hist(data.dropna(), bins=20); a.set_title(ttl)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def full_evaluation(run_dir, tag="best", episodes=100, difficulties=(0.0, 0.5, 1.0), video=True, n_video=6, seed0=50_000, output_dir=''):
    out = os.path.join(run_dir, f"eval_{tag}") if output_dir == '' else os.path.join(run_dir, output_dir); os.makedirs(out, exist_ok=True)
    model, vn = load_policy(run_dir, tag)
    res, summ = {}, {}
    for d in difficulties:
        df = evaluate_policy(model, vn, episodes, d, seed0)
        df.to_csv(os.path.join(out, f"episodes_d{d}.csv"), index=False)
        res[d], summ[str(d)] = df, summarize(df)
        s = summ[str(d)]
        print(f"[difficulty {d}] success {s['success_rate']:.1%} (95% CI {s['ci95'][0]:.2f}-{s['ci95'][1]:.2f}) "
              f"outcomes {s['outcomes']} | time {s['time_succ_mean']} | peak F {s['peak_force_all_mean']:.1f} N")
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(summ, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    plot_eval(res, os.path.join(out, "eval_summary.png"))
    if video:
        record_video(model, vn, os.path.join(out, f"{tag}_model_eval.mp4"), difficulty=max(difficulties),
                     seeds=range(seed0, seed0 + n_video))
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--tag", default="best")
    ap.add_argument("--episodes", type=int, default=100); ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_dir", type=str, default="eval")
    a = ap.parse_args()
    full_evaluation(a.run, a.tag, a.episodes, video=not a.no_video, seed0=a.seed, output_dir=a.output_dir)