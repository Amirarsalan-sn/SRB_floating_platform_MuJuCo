# Free-Floating Dual-Arm Satellite Capture (MuJoCo + PPO)

A planar (2D) simulation of a free-floating spacecraft with two 2-DOF arms that learns, with reinforcement learning, to **make contact with a drifting and spinning target, grasp it, and null the relative motion** gently. The platform and arm parameters are taken from the [Space Robotics Bench (SRB)](https://github.com/AndrejOrsula/space_robotics_bench) assets (floating platform with thrusters and reaction wheel, "Levion" dual arms). The simulation itself is a custom MuJoCo + Gymnasium environment.
To see the results and different reward functions tried to train the agent, [see section 7 and 8](#7-experiments-reward-functions).

---

## 1. Overview

| Item | Value                                                                                                    |
|---|----------------------------------------------------------------------------------------------------------|
| Simulator | MuJoCo (zero gravity, planar joints)                                                                     |
| Environment API | Gymnasium (`CaptureEnv`)                                                                                 |
| Algorithm | PPO (Stable-Baselines3), MLP policy, `VecNormalize`                                                      |
| Task | Capture a free-flying cube: both arms in contact, relative speed and spin below tolerance for a hold time |
| Randomization | Target position, bearing, yaw, linear velocity, spin rate (difficulty curriculum)                        |
| Final result | 99.6/100 (on average) successes at every evaluated difficulty                             |

---

## 2. Simulation environment

### 2.1 Why MuJoCo and a custom environment
SRB runs on NVIDIA Isaac Sim (USD assets). For this project the task was reduced to a **2D formulation** and re-implemented in MuJoCo, using the SRB robot parameters (masses, thruster layout, actuator gains) so the model stays faithful to the original assets. The SRB assets are CC0-licensed. The USD files were converted to OBJ meshes, which `build_mjcf.py` references from the `meshes/` folder.

### 2.2 Physical model (`build_mjcf.py` → `capture.xml`)
- **Zero gravity**, time step `0.002 s`, `implicitfast` integrator.
- **Platform**: three joints (slide `px`, slide `py`, hinge `pyaw`), mass 25 kg, inertia diag (1.2, 1.2, 0.67). A hidden box (0.4 x 0.4 x 0.655 m) is used for collisions; the visual mesh is the SRB platform.
- **Reaction wheel**: hinge `rw` (mass 2 kg) driven by a torque motor with control range ±0.05 N·m.
- **Arms** (left and right, each with a shoulder and an elbow, both vertical-axis hinges):
  - Shoulder range ±89.4°.
  - Elbow range −149.25° to −20.55° (left) and +20.55° to +149.25° (right).
  - Upper link 0.32 m, forearm tip site 0.36 m beyond the elbow.
  - Position actuators with `kp = 400`, `kv = 80`, torque limit ±15 N·m (the SRB `LevionArms` actuator gains).
  - Initial pose `q_init = [0, -0.4, 0, 0.4]` rad (arms folded against the body).
- **Target**: a box 0.3 x 0.3 x 0.2 m, mass 5 kg, with its own planar joints (`tx`, `ty`, `tyaw`).
- **Collision filtering**: the target collides with the platform box and with the arm links (link1/link2). Arm-to-platform and arm-to-arm collisions are disabled (matching SRB's `enabled_self_collisions=False`).
- **Contact parameters**: `solref = 0.01 1`, `solimp = 0.9 0.95 0.001`, friction `0.5 0.01 0.01`.

### 2.3 Thrusters
The SRB floating platform has 8 one-way thrusters. The environment reproduces the planar allocation: the policy outputs a desired (Fx, Fy, torque) command, which is mapped through the allocation matrix `ALLOC` to 8 thrust values clipped to [0, 1], each producing `F_THR = 5 N`. The resulting force and torque are applied to the platform body (`xfrc_applied`), with the force rotated by the platform yaw. The yaw command also drives the reaction wheel (`0.05 * RW_GAIN * a[2]`, `RW_GAIN = 0.525`).

---

## 3. Scenario

Each episode:
1. The platform starts at the origin at rest, arms folded.
2. The target spawns **3 to 4 m** away at a bearing of ±0.5 rad, with a random yaw in [−π, π].
3. The target gets a random linear velocity `k * U(-0.1, 0.1)` m/s per axis and a spin `k * U(-0.2, 0.2)` rad/s, where `k` is the **difficulty** (0 = stationary target, 1 = full drift and spin).
4. The agent has up to **1000 policy steps** (`dt = 25 * 0.002 = 0.05 s`, so 50 s) to capture the target.

**Success**: both arms touch the target and, for **20 consecutive steps (1 s)**, the relative linear speed is below `V_TOL = 0.02 m/s` and the relative angular speed below `W_TOL = 0.05 rad/s`.

**Termination**:
- success,
- contact force above `F_LIM` (too hard),
- target farther than 10 m (lost),
- truncation at 1000 steps.

**Contact flags**: a contact counts for an arm only if it is on that arm's forearm body and within `TIP_R` (28 cm) of the arm's tip site . The force is the sum of normal contact forces on the target over the 25 physics sub-steps.

---

## 4. Environment interface

### 4.1 Action space (7 values in [−1, 1])
| Index | Meaning                                                                         |
|---|---------------------------------------------------------------------------------|
| 0, 1 | Platform thrust command in x and y (body frame)                                 |
| 2 | Platform yaw command (thrusters plus reaction wheel)                            |
| 3–6 | Target joint angles of left shoulder, left elbow, right shoulder, right elbow   |

Arm commands pass through a first-order low-pass filter (`cmd = a*cmd + (1-a)*target`, with `a=0.8`) so the position targets cannot jump.

### 4.2 Observation (platform frame)
- Target position relative to platform (2) and relative velocity (2)
- sin and cos of the relative yaw (2) and relative yaw rate (1)
- Platform velocity (2) and yaw rate (1)
- Arm joint angles (4) and velocities (4)
- Lef and right tip to cube positions (4)
- Left and right contact flags (2)

This gives 24 values.

---

## 5. Algorithm: PPO

Stable-Baselines3 PPO with a separate-network MLP policy.

| Hyperparameter | Value                                                          |
|---|----------------------------------------------------------------|
| Policy / value network | 512-512-256, tanh                                              |
| Initial log std | −0.5                                                           |
| Learning rate | 3e-4, linearly decayed, floored at 5%                          |
| Rollout length | 512 steps per environment                                      |
| Batch size / epochs | 1024 / 10                                                      |
| Discount / GAE lambda | 0.995 / 0.95                                                   |
| Clip range | 0.2                                                            |
| Entropy coefficient | 0.003                                                          |
| Value coefficient, grad clip, target KL | 0.5, 0.5, 0.05                                                 |
| Normalization | One `VecNormalize` wrapper (observations and rewards, clip 10) |
| Parallel environments | `SubprocVecEnv`, up to 16                                      |
| Total steps | 10M (two 5M steps training)                                    |
| Seed | 43                                                             |

**Curriculum**: difficulty rises linearly from 0 to 1 during the first 30% of training (`--curriculum-frac 0.3`).

**Important**: the `VecNormalize` statistics must be saved and loaded together with the model.

---

## 6. Code structure

| File | Role |
|---|---|
| `build_mjcf.py` | Generates `capture.xml` (platform, arms, target, actuators, contact settings) from the converted SRB meshes |
| `capture.xml` | Generated MuJoCo model |
| `srb_capture_env.py` | `CaptureEnv` Gymnasium environment: dynamics wrapper, thruster allocation, observations, contact logic, reward, success and termination |
| `train.py` | PPO training with callbacks: episode logger, curriculum, periodic best-model evaluation, checkpoints, training plots |
| `eval_capture.py` | Evaluation: deterministic rollouts, per-difficulty statistics with Wilson 95% confidence intervals, summary plots, videos with an on-screen overlay |

### Callbacks in `train.py`
- **EpisodeLogger**: writes every finished episode to `episodes.csv` (return, length, success, time, peak force, contact speed, push, rotation, final relative speeds, difficulty).
- **Curriculum**: sets the environment difficulty every rollout.
- **BestEvalCallback**: every 100k steps evaluates 30 episodes at difficulty 1.0 on fixed seeds, saves the best model by (success rate, mean return) together with its `VecNormalize` stats.
- **CheckpointCallback**: saves the model and normalization stats every 1M steps.


---

## 7. Experiments (Reward Functions)
In this part, we will go through different reward functions that were tested, see their problems and their effects on the learned policy.

In general, the reward functions have the following form:

$$
reward = RelMotionCoef\times RelMotionReward + BearingCoef\times BearingReward
$$
$$
+ttCoef\times TiptoTipDistanceReward
$$
$$
reward += ContactReward + SuccessReward + TooHardPenalty
$$

Each different reward function has its own implementation of the reward components and its own choice of coefficients.

### 7.1 Reward No.1
The idea behind every reward function tried for the training of the floating platform is to guid the robot towards the cube. So, the closer to the cube the higher the reward, but if the reward only depends on the position, the robot might learn to approach the target up to a certain distance and then stop (and still get rewarded). To avoid that, we can make the reward depend on the relative approaching speed instead. So, at each distance, we define an optimal approach speed for the tips of the robot's arms `vstar`, and encourage the robot to keep its speed close to this value at a specific distance.

Having $\overrightarrow{d}$ as the distances of the two arm tips to the center of the cube we can derive the current approaching speed of the two arm tips at each step of the simulation as:

$$
\overrightarrow{V_x} = \frac{\overrightarrow{PrevD} - \overrightarrow{d}}{dt}
$$

This will allow us to define the rest of the components as follows:

$$
\overrightarrow{V^ *} = np.clip\left(0.3\times\overrightarrow{d}, 0.03, 0.5\right)
$$
$$
RewardTip = np.mean\left(\overrightarrow{V_x} -\frac{\overrightarrow{V_x}^2}{2\overrightarrow{V^ *}}\right)
$$
$$
g = np.clip\left(1-\frac{\overrightarrow{d}.mean() - 0.3}{0.6}, 0, 1\right)
$$
$$
RelMotionReward = dt\times(2\times RewardTip-0.5\times g\times RelativeVelocity
$$
$$
-2\times g\times RelativeAngularVelocity)
$$
$$
TiptoTipDistanceReward = dt\times max\left(0, 1-\frac{TiptoTipDistance}{0.3}\right)
$$
$$
reward_1= RelMotionReward - TiptoTipDistanceReward - 0.005
$$
$$
ContactReward = 0.05
$$
$$
SuccessReward = 20
$$
$$
TooHardPenalty = -10
$$

The numbers and coefficients are empirically chosen. $RewardTip$ is a function that picks positively at `vstar`, and outputs negative values if the approaching speed is to far away from `vstar`. The exponentiation and divisions are done elementwise. 

![First approach](Images/approach1.png)

`g` is the relative gate, it controls the importance of cube's velocity and angular velocity relative to robot. The closer the robot gets to the cube, the more the value of `g` will be, which increases the gain of relative velocity and relative angular velocity in the reward function. Meaning, the closer the robot gets to the cube it pays more attention to decrease its relative velocity and w (angular velocity).
In this case, `g` starts to grow from zero when the tips' distance is 0.9 meters and becomes 1 if the distance is 0.3 to the cube's center. Relative velocity and w are calculated by the environment, taking the w of the robot itself into account (relative velocity in a spinning frame).

The reason $dt$ is multiplied to the motion rewards and tip to tip reward is to keep the accumulated rewards throughout an episode small compared to the success and too hard rewards. It will also keep the reward more or less close to the distance traveled by the robot because time*velocity equals distance.

We could also only calculate the approaching speed of the center of the robot to the center of the cube, but this way the robot learns to get the tips of its arms closer to the cube not merely its body. It also teaches the robot to apply force towards the center of the cube.

The $-0.005$ reward is a hover penalty that aims to discourage robot from the case in which the robot approaches the cube but stops at a certain distance never to touch it.

The `F_LIM` value here is 150N.

It is worth noting that initially contact to the cube was counted as true when any point of an arm touched the cube (it changed later in the last reward function and you will see why).
#### Results
As the result of this reward function, the robot learnt to approach the cube but never touch it. Because $TooHardPenalty$ was too high, and during the exploration (while the agent still hasn't learnt to approach the cube slowly) robot experiences several hard collisions with the object resulting into thinking the best way to maximize the reward os to just get close and stay there.

![reward 1 result](Images/reward1.gif)
### 7.2 Reward No.2
As a result of the previous reward, we increase contact reward and decrease the too hard penalty. But we don't decrease the penalty much, because in that case robot would learn to approach the cube fast, give the cube a strong touch, get high reward, and end the episode!

$$
ContactReward = np.clip\left(\frac{\text{F LIM}}{\text{step peak} + 0.001}, 1, 5\right) + \begin{cases} 
+2 & \text{if contact} \\
+2 + 4  &\text{if contact with both arms}
\end{cases}
$$
$$
TooHardPenalty = -7
$$


Everything else stays the same. Note that now $ContactReward$ is not multiplied to $dt$, and on arm contact still pays positive reward but double arm contact pays much more. Also, the less the contact force the higher the reward (see the term inside `np.clip`). `step_peak` is the peak force applied to the cube by the robot in a simulation step which is calculated by the environment.

#### Result

![reward2 result](Images/reward2.gif)

We can now see that the robot actually tries to touch the cube, however, its touches are in a way that throw the object further away with more relative speed and w. Hence, increaseing the gains for relative motion component of the reward might be a good fix for. In this way, that robot will know it shouldn't just touch the cube, it should also pay attention to the concequences of its touchs.
### 7.3 Reward No.3 (First Unsuccessful Successful Capture)

$$
\overrightarrow{V^*} = np.clip\left(0.3\times\overrightarrow{d}, \textbf{0.2}, 0.5\right)
$$
$$
g = np.clip\left(1-\frac{\overrightarrow{d}.mean() - \textbf{0.5}}{\textbf{0.7}}, 0, 1\right)
$$
$$
RelMotionReward = dt\times(2\times RewardTip-0.5\times g\times RelativeVelocity
$$
$$
-2\times g\times RelativeAngularVelocity - \textbf{0.01})
$$
$$
reward_3= \textbf{2}\times RelMotionReward - TiptoTipDistanceReward
$$
$$
ContactReward = np.clip\left(\frac{\text{F LIM}}{\text{step peak} + 0.001}, 1, \textbf{10}\right) + \begin{cases} 
+2 & \text{if contact} \\
+2 + 4  &\text{if contact with both arms}
\end{cases}
$$
#### Result

![reward 3 results](Images/reward3.gif)

Great! Now our robot can approach, touch, and bring the relative speeds close to zero while doing it gently! So is it a capture? Well depending on the definition I just wrote yes, but it's not quite what we wanted to achieve.

We need to make the robot face the object!

### 7.4 Reward No.4 (First Successful but Unreliable Capture)

$$
\overrightarrow{r} = TargetPosition - RobotPosition
$$
$$
\theta = arctan\left(\frac{\overrightarrow{r}[1]}{\overrightarrow{r}[0]}\right) - RobotYaw
$$
$$
Bearing = \left(\theta + \pi \right) \text{ mod } 2\pi-\pi
$$
$$
BearingReward = dt\times(1 - cos(\theta)), \text{or}, dt\times(1 - cos(Bearing))
$$
$$
TiptoTipDistanceReward = dt\times max\left(0, 1-\frac{TiptoTipDistance}{\textbf{0.15}}\right)
$$
$$
reward_4= \textbf{3}\times RelMotionReward - \textbf{2} \times \textbf{BearingReward} - TiptoTipDistanceReward
$$
$$
ContactReward = np.clip\left(\frac{\text{F LIM}}{\text{step peak} + 0.001}, \textbf{0.05}, 10\right) + \begin{cases} 
+2 & \text{if contact} \\
+2 + 4  &\text{if contact with both arms}
\end{cases}
$$

$\theta$ is the  bearing of the cube relative to the platform's front. $Bearing$ is the same except that $Bearing \in [-\pi, \pi]$.

Now the robot tries to approach the object while facing it.
#### Results

![reward 4 results](Images/reward4.gif)

No robot actually learnt to capture the object! However, most of the times the episode failed due to too hard touch. Also,
this reward was not reliable across different training seeds. The robot's policy mostly used to converge to hover around the cube.
The reason is simple, this reward still pays positive if the approaching speed of robot's tips is close to zero at any distance. 
Moreover, with this reward, touching and holding the cube (like reward 3) pays more than a successful episode!

### 7.5 Reward No.5

One reason most episodes resulted in `TOO_HARD` outcome in the previous with the previous case, the arms actuators almost instantly moved the arm to the desired target angels. Slowing down the actuators might help robot touch the cube in a more gentle way (the actuators' speed of the arm are not controlable by the robot).
We can fix this by introducing a low pass filter to the arm commands:

$$
ArmCmd = 0.8\times ArmCmd + 0.2\times PolicyOrderedCmd
$$

Having this and the lessons we learnt from reward function No.4 we can derive our new reward function:

$$
\overrightarrow{V^ *} = np.clip\left(0.3\times\overrightarrow{d}, \textbf{0.05}, 0.5\right)
$$
$$
RewardTip = np.clip\left(np.mean\left(10\times\left(-\left(\overrightarrow{V_x} - \overrightarrow{V^ *}\right)^2 + 0.1\right)\right), -2, 2\right)
$$
$$
reward_5= \textbf{4}\times RelMotionReward - \textbf{3} \times BearingReward - \textbf{2}\times TiptoTipDistanceReward
$$
$$
ContactReward = np.clip\left(\frac{\text{F LIM}}{\text{step peak} + 0.001}, 1, 10\right) + \begin{cases} 
+2 \text{ and discard } reward_5 & \text{if contact} \\
+2 + 4 \text{ and discard } reward_5 &\text{if contact with both arms}
\end{cases}
$$
$$
SuccessRewards = 20 + 0.9\times 16\times min\left(\text{MAX STEPS} - t, 200\right)
$$

This new tip reward results in negative rewards for hovering, and also defines a narrower positive region around `vstar`.
Therefore, it establishes a harder constraint on following `vstar`.

![approach 2](Images/approach2.png)

Note that, now if robot touches the cube, the $reward_5$ part of the total reward is discarded (for that specific step), leaving only the positive reward for touch.
The intuition behind is to even encourage the robot more to approach and touch the cube. Also when the robot tries to grab the object, lots of
wiggles and small changes in cube's position happen, which results in sudden changes in relative speeds, which then result in big negative rewards for the robot until it fully catches and holds the object. This can again converge to hovering!


Also note that with this new success reward, now a successful episode pays more than an episode in which the robot touches the cube and just hold this touch.
#### Result

![reward 5 results](Images/reward5.gif)


The robot can now actually catch! But the cube slips because of the angle the robot tries to hold the cube in.
### 7.6 Reward No.x
After several rounds of changing, observing, evaluating, and updating the reward, I present you the final golden reward which made the robot to actually capture the cube the way we want it to!

While trying to solve the issue of reward number 5, the biggest issue was that with each new reward function, the robot's policy often used to converge into something that could touch the cube,
hold it for throughout the episode (thus lots of reward) but don't capture it with its both arms (what we want). Like the case in reward 3. 
Some examples are shown here:

![examples](Images/examples.gif)

Now our problem is not the capture itself, because the robot seems to be able to come up with creative ideas in grabbing the object. Our problem is to force the robot to learn how to capture the cube with its both hands.

$$
RewardTip = -np.mean\left(np.clip\left(\left|\overrightarrow{V_x} - \overrightarrow{V^*}\right|\right), 0 , 2\right)
$$
$$
\text{calm w} = e^{-\frac{RelativeVelocity}{0.05} - \frac{RelativeAngularVelocity}{0.1}}
$$
$$
f = np.clip\left(1 - \frac{\text{step peak}}{\text{F LIM}}, 0.05, 1\right)
$$
$$
\text{hold one contact (call it h1)}  = 2 + 3\times f
$$
$$
\text{hold two contact (call it h2)} = 4 + 7\times f
$$
$$
ContactReward =\begin{cases} 
\text{h1}\times \left(0.3 + 0.7\times \text{calm w}\right)  \text{ and discard } reward_5 & \text{if contact} \\
\left(\text{h1}+\text{h2}\right)\times \left(0.3 + 0.7\times \text{calm w}\right) \text{ and discard } reward_5 &\text{if contact with both arms}
\end{cases}
$$
$$
TooHardPenalty = -100
$$

I also decided to count contact as true only when the higher part (28cm) of robot's forearm touched the cube. Additionally, another change I made, was the addition of the cube's center position relative to the arm tips, to the observation space. Before this, the observation space didn't have tip-to-cube positions. This would help the policy better understand where the tips are located, not having to learn an inverse kinematics task alongside its actual goal :).

The new $RewardTip$ makes the approaching constraint even harder. That's because sometimes the agent learnt to just keep its tips very close to the cube and orbit the cube avoiding touching it (HOVERING AGAIN!).

This new function, along with the new contact policy, prevents robot to hold the cube in weired ways. It will also encourage the agent to close both of its arms to the cube.

![approach 3](Images/approach3.png)

Note that now the only positive reward comes from touching the object, and touching with both hands has more reward than touching with just one hand. `calm_w` measures the relative speed and w during contact, the less the values, the closer `calm_w` gets to 1, which, as a result, increases the final $ContactReweard$. Therefore, gentel approaches and contacts are appriciated more.

Now that we have a term to pay more reward for more gentle approaches, we can increase `F_LIM = 400`. Sometimes during training, `F_LIM` does not allow the robot to fully experience capturing with both hands, because learning both-hands capture often brings high spikes to the contact forces, thus if `F_LIM` is low, the robot never gets the chance to know how a 2-hand capture looks like, 
to then be able to improve it with more gentle methods.

#### Result: Absolute Success!

![reward x](Images/rewardx.gif)

#### Training

The robot was trained two times with this reward. First, a 5M steps with seed 43 and hyperparameters:

```python
model = PPO(
            "MlpPolicy", venv, device=device, seed=args.seed, verbose=1,
            learning_rate=lambda p: args.lr * max(p, 0.05),
            n_steps=args.n_steps, batch_size=args.batch, n_epochs=10,
            gamma=0.995, gae_lambda=0.95, clip_range=0.2, ent_coef=0.003,
            vf_coef=0.5, max_grad_norm=0.5, target_kl=0.05,
            policy_kwargs=dict(net_arch=dict(pi=[512, 512, 256], vf=[512, 512, 256]),
                               activation_fn=nn.Tanh, log_std_init=-0.5))
```
![train 1](Images/train1.png)

Then a second time 5M step training with the same seed and hyperparameters were user to fine tune the policy:

![train 2](Images/train2.png)

## 8. Final evaluation

Command:
```bash
python eval_capture.py --run runs/<run_name> --tag best --episodes 100
```
This runs deterministic rollouts at difficulty 0.0, 0.5 and 1.0 on seeds 50000 and up, reports 95% Wilson confidence intervals, and writes `eval_summary.png`, `metrics.json`, per-episode CSVs and videos.

| Difficulty | Episodes | Success | 95% CI | Mean capture time | Mean peak force |
|---|---|---|---|---|---|
| 0.0 | 100 | 100% | 0.96–1.00 | 7.51 s | 141.3 N |
| 0.5 | 100 | 100% | 0.96–1.00 | 7.43 s | 140.5 N |
| 1.0 | 100 | 100% | 0.96–1.00 | 7.31 s | 149.4 N |

100 successes in 100 episodes means the success rate is at least 96% at 95% confidence, not exactly 100%. **TODO**: add results for fresh seeds and more episodes, and the figures `eval_summary.png` and `training_curves.png`.

As you can see, the best model, was able to capture the cube with mean peak force below 150N (as we wanted)!

More tests on the best model was done using different seeds each containing 1000 episodes for more accurate evaluation.

### seed 31

![eval summary 31](Images/eval_summary31.png)

### seed 893

![eval summary 893](Images/eval_summary893.png)


### seed 2222

![eval summary 2222](Images/eval_summary2222.png)


Model showed consistent results over different seeds (success rate above 99%, mean peak force below 150N).

---

## 9. Reproducing the results

```bash
pip install mujoco gymnasium stable-baselines3 torch numpy pandas matplotlib imageio pillow
python build_mjcf.py                       # writes capture.xml
python train.py --steps 20000000 --name my_run
python eval_capture.py --run runs/my_run --tag best --episodes 100
```
Resume or fine-tune: `python train.py --init-run runs/my_run --init-tag best --lr 1e-4 --name my_run_ft`. The observation size must match the checkpoint.

---

## 10. Acknowledgements
Robot and spacecraft assets: Space Robotics Bench (CC0). Simulation: MuJoCo. RL: Stable-Baselines3.
