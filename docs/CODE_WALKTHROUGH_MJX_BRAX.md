## The 30-second explanation

**MuJoCo defines the physics, MJX executes that physics with JAX, MuJoCo
Playground provides the RL environment interface, and Brax trains the PPO
policy.**

This project uses Brax's training system; it does not use the old Brax rigid-body
physics engine for the humanoid simulation.

## What each library does

| Layer | Job in this project | Main evidence in the code |
| --- | --- | --- |
| MuJoCo | Loads the XML model, defines bodies, joints, actuators, contacts, and supports the desktop viewer | `mujoco.MjModel.from_xml_path(...)` in `biomechanics_env.py` |
| MJX | Represents the MuJoCo model/data as JAX-compatible arrays and advances physics | `mjx.put_model`, `mjx.forward`, and `mjx.step` in `biomechanics_env.py` |
| JAX | Runs array operations on CPU/GPU and supplies JIT compilation, batching, random keys, and functional loops | `jax.jit`, `jax.vmap`, `jax.lax.scan`, and `jax.random` |
| MuJoCo Playground | Supplies `MjxEnv`, `State`, and wrapper conventions connecting an MJX environment to training | `BiomechanicsJoystickEnv(mjx_env.MjxEnv)` |
| Brax | Supplies PPO, policy/value networks, training wrappers, checkpointing, and inference helpers | `ppo.train(...)` in `train.py` and checkpoint/network code in `evaluate.py` |

A useful analogy is:

- MuJoCo XML is the robot's body and the laws of its world.
- MJX is the high-speed physics calculator.
- The environment is the task, teacher, and scorekeeper.
- PPO is the learning algorithm.
- The policy network is the student's learned controller.


## A good order for walking through the files

### 1. `biomechanics_model.py`: building the human

Start at `HumanSpec` and `build_trainable_scene_xml`.

`HumanSpec` describes anthropometric inputs such as mass, height, sex, and
`alpha`. The code first obtains a base human XML from the neighboring
`mujoco-biomechanics` generator. It then modifies that XML for reinforcement
learning:

- tunes joints and passive damping;
- unlocks and controls selected trunk and leg joints;
- adds position actuators;
- adds stable foot contact geometry;
- configures collision filters;
- adds flat or rough terrain;
- adds an initial keyframe.

The output is still a normal MuJoCo XML file. It describes the physical model;
it does not contain the learned controller.

What to say:

> “This file constructs the body that will be simulated. I start from a
> biomechanical human generator, then make the result suitable for locomotion
> learning by adding actuators, reliable feet, collision rules, and joint
> tuning.”

### 2. `biomechanics_env.py.__init__`: moving from MuJoCo to MJX

Open `BiomechanicsJoystickEnv`, which inherits from Playground's `MjxEnv`.
Its constructor performs the important conversion:

```python
self._mj_model = mujoco.MjModel.from_xml_path(str(self._xml_path))
self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
```

`_mj_model` is the conventional MuJoCo model used for model inspection and
visualization. `_mjx_model` is the JAX-compatible version used in the fast
training loop. The default implementation is `jax`.

The constructor also finds actuator/joint indices, builds the neutral control
pose, assigns an action scale to every controlled joint, locates feet and body
parts, and loads optional BVH reference motion.

Why both models are kept:

- MJX is suitable for compiled, batched training.
- Conventional MuJoCo integrates naturally with the interactive viewer.
- They represent the same model, but in forms suited to different work.

### 3. `reset`: creating one RL episode

Open `BiomechanicsJoystickEnv.reset`.

A reset:

1. Splits a JAX random key into independent keys. JAX randomness is explicit;
   functions receive a key and split it instead of using hidden global random
   state.
2. Places the human in the standing pose with small randomized joint offsets.
3. Creates an MJX `Data` object containing `qpos`, `qvel`, actuator control, and
   all other physics state.
4. Calls `mjx.forward` so derived physics quantities are consistent.
5. Samples a joystick command `[x velocity, y velocity, yaw velocity]`.
6. Stores episode bookkeeping in `info`, including the command, previous
   action, gait phase, torque disturbance mode, and BVH clip.
7. Builds the initial observation and returns a Playground `State`.

The returned state contains:

- `data`: the MJX physics state;
- `obs`: input to the neural networks;
- `reward`: the latest scalar score;
- `done`: whether the episode ended;
- `metrics`: named values used for logging and diagnosis;
- `info`: internal state needed by the environment.

### 4. `_get_obs`: what the neural networks can see

The policy observation called `state` contains signals such as:

- root linear and angular velocity in the body's local frame;
- projected gravity, which tells the controller how the body is oriented;
- the three-component joystick command;
- joint positions and velocities;
- the previous action;
- optional gait phase and BVH reference target.

The environment also creates `privileged_state`, which adds information such as
full physical quantities, actuator forces, foot positions, and contacts.

The network config in `config.py` uses:

```text
policy_obs_key = "state"
value_obs_key  = "privileged_state"
```

This is asymmetric actor-critic training. The policy—the controller that will
actually be used—gets the smaller observation. The value network gets richer
information during training so it can estimate expected return more easily.

### 5. `step`: one action-to-reward transition

Open `BiomechanicsJoystickEnv.step`. This is the center of the environment.

The policy outputs one normalized value in `[-1, 1]` for each actuator. These
are not raw torques. The environment:

1. clips invalid/out-of-range actions;
2. smooths the new action with the previous action;
3. scales each action for its particular joint;
4. adds it to the neutral pose to create position-actuator targets;
5. advances MJX physics;
6. optionally resamples the joystick command;
7. constructs the next observation;
8. calculates reward and termination;
9. returns a new state with `state.replace(...)`.

MJX/JAX code is written in a functional style. Instead of freely mutating a
large simulator object, a step transforms an old state into a new state. This
is what lets JAX trace, compile, and batch the calculation.

#### Physics substeps

`step_with_joint_torque_injection` uses:

```python
jax.lax.scan(single_step, data, substep_keys)
```

The control interval is normally `0.02 s`, while the physics interval is
normally `0.005 s`. Therefore one policy action is held across four physics
substeps. At each substep the code can inject randomized joint torques (RFI or
RAO), writes the motor targets, and calls:

```python
mjx.step(self._mjx_model, current_data)
```

`lax.scan` expresses the repeated loop in a form JAX can compile efficiently.

### 6. Reward: defining what “good walking” means

Open `_get_reward`. PPO only knows the scalar reward; this function therefore
defines the behavior the policy is encouraged to discover.

Positive terms include:

- survival;
- tracking the requested joystick velocity;
- progress along the requested direction;
- upright torso and head;
- suitable body height and posture;
- alternating gait/foot behavior;
- optional sine or BVH reference imitation.

Costs include:

- getting stuck or moving when commanded to stand;
- excessive or rapidly changing actions;
- bad trunk/joint posture;
- strong contacts;
- foot sliding and swing-foot dragging;
- insufficient swing clearance;
- low body height, overspeed, and unwanted vertical/angular motion.

The reward is clipped, non-finite values are sanitized, and a fall receives a
large negative reward. `_get_done` ends an episode when the root is too low, the
torso is strongly tipped, or the state contains invalid numbers.

An important explanation point is that reward engineering is part of the
controller design. A velocity-only reward can be exploited by sliding. The
contact, foot, posture, and smoothness terms were added to make the learned
motion closer to the intended gait.

### 7. `train.py`: how MJX connects to Brax PPO

Start with `main`, then jump to `run_training`.

`main` parses the command line and constructs:

- `EnvConfig`: what physical task/environment to build;
- `TrainConfig`: how to run the experiment.

`run_training` creates a training environment and a nominal evaluation
environment, creates the PPO configuration, builds the neural network factory,
and finally calls:

```python
ppo.train(
    environment=env,
    eval_env=eval_env,
    ...
)
```

That call hands the environment API to Brax. Conceptually, Brax PPO repeatedly:

1. asks the policy for actions;
2. runs those actions through the MJX environment;
3. stores observations, actions, rewards, done flags, values, and log
   probabilities;
4. estimates advantages with GAE;
5. updates the policy using PPO's clipped objective;
6. trains the value network to predict returns;
7. evaluates and saves checkpoints.

PPO's clipping prevents a single update from moving the policy too far from the
policy that collected the experience. This usually makes it a stable choice for
continuous-control locomotion.

### 8. Why the code runs many environments at once

The wrappers in `train.py` prepare the single-environment API for PPO:

- `BiomechanicsVmapWrapper` applies `jax.vmap` to `reset` and `step`, producing
  a batch of independent humans in one compiled operation.
- `EpisodeWrapper` tracks episode length and action repeat.
- `ConditionalAutoResetWrapper` resets completed environments so data
  collection can continue.
- `PerEpisodeDomainRandomizationVmapWrapper` does the same batching while
  selecting a randomized MJX model for each episode.

The normal PPO configuration uses 1,024 parallel environments. This is why MJX
and JAX matter: GPUs are most effective when executing the same array program
for a large batch. A Python loop over 1,024 conventional simulator objects would
not have the same execution model.

Three JAX transformations are worth remembering:

- `jax.jit`: compile a whole numerical function for the selected device;
- `jax.vmap`: automatically apply one function across a batch;
- `jax.lax.scan`: compile a repeated state transition such as physics substeps.

The first call can be slow because JAX compiles the program. Later calls reuse
the compiled executable and are much faster.

### 9. Robustness: domain randomization and torque disturbances

`randomize_single_model` and `domain_randomize` vary numeric fields of the MJX
model, including human height, mass/inertia, and floor friction. The topology—
the set of bodies and joints—does not change. A bank of randomized numeric MJX
models is constructed and an environment selects one at episode reset.

This is efficient because the code does not regenerate and recompile a new XML
inside every training step.

The environment also applies external joint-torque disturbances. RFI samples a
new disturbance during physics substeps; RAO uses an episode-level offset. The
batched wrapper forces an exact half-and-half split when enabled. These methods
teach a policy that is less dependent on one perfectly nominal body.

Evaluation deliberately disables these training disturbances and uses the
nominal model, so reported behavior is consistent.

### 10. `config.py`: the main PPO choices

`default_biomechanics_ppo_config` contains the base training setup:

- 50 million environment steps;
- 1,024 training environments and 32 evaluation environments;
- PPO/GAE settings such as discount, clipping, entropy, and learning rate;
- observation normalization;
- policy and value networks with hidden sizes `(512, 256, 128)` and SiLU
  activations;
- separate policy and privileged-value observation keys.

Command-line arguments in `train.py` can override selected values. The final
effective environment and Brax configuration is saved in each run's
`config.json`, while checkpoints contain trained network parameters and the
metadata needed to rebuild the networks.

### 11. `evaluate.py`: loading and viewing a learned policy

`load_ppo_policy` loads a Brax checkpoint, reconstructs the same PPO network
architecture, and creates an inference function. `simulation_step` is JIT
compiled and performs the full controller loop:

```text
set joystick command -> policy observation -> policy action -> env.step
```

The rollout still uses MJX physics. To render it, `update_viewer_data` converts
the latest MJX data back to regular MuJoCo data with `mjx.get_data`, calls
`mujoco.mj_forward`, and synchronizes the passive MuJoCo viewer.

So training and policy rollout use the accelerated MJX representation, while
the familiar MuJoCo viewer displays the result.

## One complete step, in plain English

Suppose the command is `[0.4, 0.0, 0.2]`: walk forward at roughly 0.4 m/s with
a positive turning rate.

1. The policy receives that command together with body velocity, orientation,
   joint state, and its previous action.
2. Its neural network outputs one normalized action per controlled joint.
3. The environment turns those values into smoothed desired joint positions.
4. MJX simulates contacts, gravity, actuators, and body dynamics for four small
   physics steps.
5. The environment measures the new velocity, posture, feet, and contacts.
6. It gives a higher reward if the body followed the command while staying
   upright and walking cleanly, and subtracts costs for undesirable behavior.
7. Brax records this transition. After collecting a batch from many humans, PPO
   changes the network weights so rewarded actions become more likely.
8. This repeats millions of times. The final knowledge is in the policy's
   neural-network parameters, not in the XML.

## Important vocabulary

- **Model (`MjModel` / `mjx.Model`)**: mostly fixed physical description—bodies,
  joints, actuators, masses, and solver options.
- **Data (`MjData` / `mjx.Data`)**: changing simulation state—positions,
  velocities, controls, contacts, and derived forces.
- **`qpos`**: generalized positions; includes the floating root and joint
  positions.
- **`qvel`**: generalized velocities.
- **`ctrl`**: actuator control input. Here it contains position targets.
- **Action**: normalized neural-network output before joint scaling.
- **Observation**: numerical information given to a neural network.
- **Reward**: scalar feedback saying how desirable the last transition was.
- **Policy/actor**: network that chooses an action.
- **Value/critic**: network that predicts future accumulated reward.
- **Episode**: rollout from reset until a fall or time limit.
- **Checkpoint**: saved policy/value parameters plus reconstruction metadata.
- **Rollout**: a sequence of environment transitions produced by a policy.

## Common questions your friend may ask

**Why not train with the normal MuJoCo Python loop?**

Normal MuJoCo is excellent for simulation and viewing, but this training setup
needs large batches and compiled end-to-end computation. MJX makes the MuJoCo
step compatible with JAX transformations and accelerators.

**Does JAX learn the policy?**

JAX supplies array execution, automatic differentiation, compilation, and
batching. Brax's PPO code defines how those capabilities are used to optimize
the policy.

**Does Brax control the human?**

During training, Brax builds and optimizes the controller network. At runtime,
the learned policy maps observations to actions. The environment transforms
those actions into actuator targets, and MJX computes the physical result.

**Why are actions position targets rather than torques?**

The XML uses position actuators. Position targets provide a lower-level
impedance-like control layer, making the policy's problem more manageable than
learning every raw motor torque directly. Separate randomized torques can still
be injected as disturbances.

**Why is the reward so complicated?**

“Move at the requested speed” is not enough to specify walking. A policy may
discover sliding, crouching, or violent movements that score well. Extra terms
encode stability, contact quality, posture, smoothness, and gait intent.

**What is learned and what is hand-designed?**

The body, actuators, observations, reward, action conversion, and PPO setup are
hand-designed. The policy and value network weights are learned. BVH data can
provide a motion target, but the network must still discover controls that make
the simulated body reproduce useful motion while obeying commands.

## Short presentation script

> “I generate a biomechanical human as a MuJoCo XML and modify it with stable
> feet, controlled joints, actuators, and training-friendly collision rules.
> My environment loads that XML with MuJoCo, then converts it to MJX so the
> physics becomes a JAX program. The controller observes body motion and a
> three-part joystick command and outputs desired positions for the controlled
> joints. Each environment step smooths those actions, runs several MJX physics
> substeps, and calculates rewards for tracking, balance, posture, and gait,
> with costs for sliding, bad contacts, and rough actions. JAX compiles and
> vectorizes this over many humans. Brax supplies PPO, which collects those
> transitions and updates the policy and value networks. Finally, I load the
> Brax checkpoint, run the learned controller with MJX, and copy the state into
> the normal MuJoCo viewer.”

## Suggested live code tour

Open these symbols in order and spend roughly one or two minutes on each:

1. `biomechanics_model.py`: `HumanSpec`, then `build_trainable_scene_xml`
2. `biomechanics_env.py`: `BiomechanicsJoystickEnv.__init__`
3. `biomechanics_env.py`: `reset`
4. `biomechanics_env.py`: `_get_obs`
5. `biomechanics_env.py`: `step` and `step_with_joint_torque_injection`
6. `biomechanics_env.py`: `_get_reward` and `_get_done`
7. `biomechanics_env.py`: `domain_randomize`
8. `config.py`: `default_biomechanics_ppo_config`
9. `train.py`: `wrap_biomechanics_training`, then `run_training`
10. `evaluate.py`: `load_ppo_policy`, `simulation_step`, and
    `update_viewer_data`

If time is short, show only items 1, 2, 5, 6, 9, and 10. That gives the complete
story from physical body to learned controller and viewer.
