import argparse, collections, csv, json, os, time
import numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from srb_capture_env import CaptureEnv
import eval_capture as ev


def make_env(rank, seed):
    def _f():
        return Monitor(CaptureEnv(difficulty=0.0, seed=seed + rank))
    return _f


class EpisodeLogger(BaseCallback):
    FIELDS = ["timesteps", "return", "length", "success", "time", "peak_force", "contact_speed",
              "push", "rot", "final_rel_v", "final_rel_w", "difficulty"]

    def __init__(self, run_dir):
        super().__init__()
        self.f = open(os.path.join(run_dir, "episodes.csv"), "w", newline="")
        self.w = csv.writer(self.f); self.w.writerow(self.FIELDS)
        self.recent = collections.deque(maxlen=200); self.difficulty = 0.0

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            if done and "episode" in info:
                g = lambda k: np.nan if info.get(k) is None else float(info[k])
                row = [self.num_timesteps, info["episode"]["r"], info["episode"]["l"], int(info["success"]),
                       g("time"), g("peak_force"), g("contact_speed"), g("push"), g("rot"),
                       g("final_rel_v"), g("final_rel_w"), self.difficulty]
                self.w.writerow(row); self.recent.append(row)
        return True

    def _on_rollout_end(self):
        self.f.flush()
        if not self.recent: return
        a = np.array(self.recent, float)
        self.logger.record("ep/success_rate", a[:, 3].mean())
        self.logger.record("ep/return", a[:, 1].mean())
        self.logger.record("ep/length", a[:, 2].mean())
        self.logger.record("ep/peak_force", np.nanmean(a[:, 5]))
        m = a[:, 3] == 1
        if m.any():
            self.logger.record("ep/time_success", a[m, 4].mean())
            self.logger.record("ep/final_rel_v_success", a[m, 9].mean())

    def _on_training_end(self):
        self.f.close()


class Curriculum(BaseCallback):
    def __init__(self, total, frac, ep_logger):
        super().__init__(); self.total, self.frac, self.ep = total, frac, ep_logger

    def _on_rollout_start(self):
        k = min(1.0, self.num_timesteps / max(1.0, self.frac * self.total))
        self.training_env.env_method("set_difficulty", k)
        self.ep.difficulty = k
        self.logger.record("curriculum/difficulty", k)

    def _on_step(self):
        return True


class BestEvalCallback(BaseCallback):
    def __init__(self, run_dir, eval_freq, n_episodes, seed0=10_000):
        super().__init__()
        self.run_dir, self.eval_freq, self.n, self.seed0 = run_dir, eval_freq, n_episodes, seed0
        self.env = CaptureEnv(difficulty=1.0)
        self.last, self.best = 0, (-1.0, -np.inf)
        self.path = os.path.join(run_dir, "eval_log.csv")
        self.f = open(self.path, "w", newline=""); self.w = None

    def _on_step(self):
        if self.num_timesteps - self.last >= self.eval_freq:
            self.last = self.num_timesteps
            self._eval()
        return True

    def _eval(self):
        vn = self.model.get_vec_normalize_env()
        df = ev.evaluate_policy(self.model, vn, self.n, 1.0, self.seed0, env=self.env)
        s = ev.summarize(df)
        row = dict(timesteps=self.num_timesteps, success_rate=s["success_rate"], mean_return=s["mean_return"],
                   time=s["time_succ_mean"], peak_force=s["peak_force_all_mean"],
                   final_rel_v=s["final_rel_v_succ_mean"], push=s["push_succ_mean"])
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row)); self.w.writeheader()
        self.w.writerow(row); self.f.flush()
        for k in ("success_rate", "mean_return", "peak_force"):
            self.logger.record(f"eval/{k}", row[k])
        score = (s["success_rate"], s["mean_return"])
        if score > self.best:
            self.best = score
            self.model.save(os.path.join(self.run_dir, "best_model.zip"))
            vn.save(os.path.join(self.run_dir, "best_vecnorm.pkl"))
            print(f"[eval] new best at {self.num_timesteps}: success {score[0]:.2%}, return {score[1]:.1f}")
        make_plots(self.run_dir)

    def _on_training_end(self):
        self.f.close()


def make_plots(run_dir):
    def rd(name):
        p = os.path.join(run_dir, name)
        try: return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 0 else None
        except Exception: return None
    ep, evl, pr = rd("episodes.csv"), rd("eval_log.csv"), rd("progress.csv")
    fig, ax = plt.subplots(3, 3, figsize=(19, 12)); ax = ax.ravel()
    roll = lambda s, w=200: s.rolling(w, min_periods=1).mean()
    if ep is not None and len(ep):
        x = ep.timesteps
        ax[0].plot(x, roll(ep["return"])); ax[0].set_title("Episode return (rolling 200)")
        ax[1].plot(x, roll(ep.success), label="train")
        if evl is not None: ax[1].plot(evl.timesteps, evl.success_rate, "o-", label="eval (difficulty 1)")
        ax[1].set(title="Success rate", ylim=(0, 1.02)); ax[1].legend()
        ax[2].plot(x, ep.difficulty); ax[2].set_title("Curriculum difficulty")
        s = ep[ep.success == 1]
        if len(s):
            ax[3].plot(s.timesteps, roll(s.time, 100)); ax[3].set_title("Time to capture [s] (successes)")
            ax[5].plot(s.timesteps, roll(s.final_rel_v, 100), label="rel v [m/s]")
            ax[5].plot(s.timesteps, roll(s.push, 100), label="push [m]"); ax[5].legend()
            ax[5].set_title("Final rel. speed and platform push (successes)")
        ax[4].plot(x, roll(ep.peak_force)); ax[4].set_title("Peak contact force [N]")
    if evl is not None:
        ax[6].plot(evl.timesteps, evl.mean_return, "o-"); ax[6].set_title("Eval mean return")
    if pr is not None:
        c = lambda n: pr[n].dropna() if n in pr else None
        for col, a_, ttl in (("train/std", ax[7], "Policy std / entropy loss"), ("train/explained_variance", ax[8], "Value explained variance / KL")):
            if c(col) is not None: a_.plot(pr.loc[c(col).index, "time/total_timesteps"], c(col), label=col.split("/")[1])
        if c("train/entropy_loss") is not None:
            t = ax[7].twinx(); t.plot(pr.loc[c("train/entropy_loss").index, "time/total_timesteps"], c("train/entropy_loss"), "r", label="entropy_loss")
        if c("train/approx_kl") is not None:
            t = ax[8].twinx(); t.plot(pr.loc[c("train/approx_kl").index, "time/total_timesteps"], c("train/approx_kl"), "r")
        ax[7].set_title("Policy std (blue) / entropy loss (red)"); ax[8].set_title("Explained variance (blue) / approx KL (red)")
    for a in ax: a.set_xlabel("timesteps"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(run_dir, "training_curves.png"), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--envs", type=int, default=max(2, min(16, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--curriculum-frac", type=float, default=0.3)
    ap.add_argument("--eval-freq", type=int, default=100_000)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--final-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--init-run", default=None)
    ap.add_argument("--init-tag", default="best")
    ap.add_argument("--ent-coef", type=float, default=0.003)
    args = ap.parse_args()

    run_dir = os.path.join("runs", args.name or time.strftime("ppo_%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=True)
    json.dump(vars(args), open(os.path.join(run_dir, "args.json"), "w"), indent=2)

    raw = SubprocVecEnv([make_env(i, args.seed * 1000) for i in range(args.envs)], start_method="spawn")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.init_run:
        venv = VecNormalize.load(os.path.join(args.init_run, f"{args.init_tag}_vecnorm.pkl"), raw)
        venv.training, venv.norm_reward = True, True
        sched = lambda p: args.lr * max(p, 0.05)
        model = PPO.load(os.path.join(args.init_run, f"{args.init_tag}_model.zip"), env=venv, device=device,
                         custom_objects=dict(learning_rate=sched, lr_schedule=sched, ent_coef=args.ent_coef))
    else:
        venv = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.995)
        #venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.995)
        model = PPO(
            "MlpPolicy", venv, device=device, seed=args.seed, verbose=1,
            learning_rate=lambda p: args.lr * max(p, 0.05),
            n_steps=args.n_steps, batch_size=args.batch, n_epochs=10,
            gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003,
            vf_coef=0.5, max_grad_norm=0.5, target_kl=0.05,
            policy_kwargs=dict(net_arch=dict(pi=[512, 512, 256], vf=[512, 512, 256]),
                               activation_fn=nn.Tanh, log_std_init=-0.5))
    fmts = ["stdout", "csv"]
    try:
        import tensorboard  # noqa
        fmts.append("tensorboard")
    except ImportError:
        pass
    model.set_logger(configure(run_dir, fmts))

    ep_log = EpisodeLogger(run_dir)
    cbs = CallbackList([
        ep_log,
        Curriculum(args.steps, args.curriculum_frac, ep_log),
        BestEvalCallback(run_dir, args.eval_freq, args.eval_episodes),
        CheckpointCallback(max(1_000_000 // args.envs, 1), os.path.join(run_dir, "checkpoints"),
                           name_prefix="ckpt", save_vecnormalize=True)])
    try:
        model.learn(args.steps, callback=cbs, progress_bar=True)
    except KeyboardInterrupt:
        print("Interrupted; saving and evaluating.")
    finally:
        model.save(os.path.join(run_dir, "final_model.zip"))
        venv.save(os.path.join(run_dir, "final_vecnorm.pkl"))
        make_plots(run_dir)
        venv.close()

    tag = "best" if os.path.exists(os.path.join(run_dir, "best_model.zip")) else "final"
    print(f"Evaluating {tag} model...")
    ev.full_evaluation(run_dir, tag=tag, episodes=args.final_episodes, video=True)
    print("Done:", run_dir)


if __name__ == "__main__":
    main()