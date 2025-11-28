TITLE: Basic Environment Usage with Gym/Gymnasium (Python)
DESCRIPTION: This snippet demonstrates how to create and interact with a ManiSkill environment using the standard Gymnasium API. It covers initializing the environment with various options like task ID, number of environments, observation mode, control mode, and rendering mode. It shows how to reset the environment with a seed, sample actions from the action space, step through the simulation, and render the scene. Rendering requires a display. The environment returns data as batched torch tensors by default.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_0

LANGUAGE: python
CODE:
```
import gymnasium as gym
import mani_skill.envs

env = gym.make(
    "PickCube-v1", # there are more tasks e.g. "PushCube-v1", "PegInsertionSide-v1", ...
    num_envs=1,
    obs_mode="state", # there is also "state_dict", "rgbd", ...
    control_mode="pd_ee_delta_pose", # there is also "pd_joint_delta_pos", ...
    render_mode="human"
)
print("Observation space", env.observation_space)
print("Action space", env.action_space)

obs, _ = env.reset(seed=0) # reset with a seed for determinism
done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    env.render()  # a display is required to render
env.close()
```

----------------------------------------

TITLE: Running Random Action Demo from Command Line (Bash)
DESCRIPTION: This snippet provides command-line examples for executing the `demo_random_action` script included with ManiSkill. It shows how to specify the environment (`-e`), run headless without a display, run with a human GUI (`--render-mode="human"`), and enable ray tracing with a specific shader (`--shader="rt-fast"`). This allows users to quickly test environments and rendering options from the terminal.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_1

LANGUAGE: bash
CODE:
```
# run headless / without a display
python -m mani_skill.examples.demo_random_action -e PickCube-v1
# run with A GUI and ray tracing
python -m mani_skill.examples.demo_random_action -e PickCube-v1 --render-mode="human" --shader="rt-fast"
```

----------------------------------------

TITLE: Installing ManiSkill Standard via Pip
DESCRIPTION: This command installs the standard release of the ManiSkill package and a compatible version of the PyTorch library using the pip package manager. It includes the '--upgrade' flag to update existing installations.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_0

LANGUAGE: Bash
CODE:
```
pip install --upgrade mani_skill torch
```

----------------------------------------

TITLE: Building Dynamic Actor in ManiSkill Scene Loading (Python)
DESCRIPTION: This snippet shows how to create a dynamic actor using `self.scene.create_actor_builder()` within the `_load_scene` method. It adds both collision and visual shapes for a box, sets its material properties (color), and specifies an initial pose using `builder.initial_pose`. The actor is then built using `builder.build()` and assigned to `self.obj`. This process runs once during environment reconfiguration and requires `sapien`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_2

LANGUAGE: python
CODE:
```
class PushCubeEnv(BaseEnv):
    # ...
    def _load_scene(self, options: dict):
        # ...
        builder = self.scene.create_actor_builder()
        builder.add_box_collision(
            # for boxes we specify half length of each side
            half_size=[0.02] * 3,
        )
        builder.add_box_visual(
            half_size=[0.02] * 3,
            material=sapien.render.RenderMaterial(
                # RGBA values, this is a red cube
                base_color=[1, 0, 0, 1],
            ),
        )
        # strongly recommended to set initial poses for objects, even if you plan to modify them later
        builder.initial_pose = sapien.Pose(p=[0, 0, 0.02], q=[1, 0, 0, 0])
        self.obj = builder.build(name="cube")
        # PushCube has some other code after this removed for brevity that 
        # spawns a goal object (a red/white target) stored at self.goal_region
```

----------------------------------------

TITLE: Downloading ManiSkill Assets Shell
DESCRIPTION: This shell command executes a Python module from the ManiSkill library to download required assets for a specific environment. Replace `<env_id>` with the identifier of the ManiSkill task/environment for which you need assets.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/tasks/index.md#_snippet_0

LANGUAGE: Shell
CODE:
```
python -m mani_skill.utils.download_asset <env_id>
```

----------------------------------------

TITLE: Initializing ManiSkill Trajectory Dataset (Python)
DESCRIPTION: The constructor (`__init__`) for the `ManiSkillTrajectoryDataset`. It opens the H5 and JSON data files, loads episode metadata and environment information, and then iterates through episodes to load trajectory data (observations, actions, termination/truncation flags, and optionally rewards/success/fail) into memory. Data is concatenated and prepared for use, including handling `uint16` types and potentially moving data to a specified device.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_6

LANGUAGE: python
CODE:
```
class ManiSkillTrajectoryDataset(Dataset):
    """
    A general torch Dataset you can drop in and use immediately with just about any trajectory .h5 data generated from ManiSkill.
    This class simply is a simple starter code to load trajectory data easily, but does not do any data transformation or anything
    advanced. We recommend you to copy this code directly and modify it for more advanced use cases

    Args:
        dataset_file (str): path to the .h5 file containing the data you want to load
        load_count (int): the number of trajectories from the dataset to load into memory. If -1, will load all into memory
        success_only (bool): whether to skip trajectories that are not successful in the end. Default is false
        device: The location to save data to. If None will store as numpy (the default), otherwise will move data to that device
    """

    def __init__(self, dataset_file: str, load_count=-1, success_only: bool = False, device = None) -> None:
        self.dataset_file = dataset_file
        self.device = device
        self.data = h5py.File(dataset_file, "r")
        json_path = dataset_file.replace(".h5", ".json")
        self.json_data = load_json(json_path)
        self.episodes = self.json_data["episodes"]
        self.env_info = self.json_data["env_info"]
        self.env_id = self.env_info["env_id"]
        self.env_kwargs = self.env_info["env_kwargs"]

        self.obs = None
        self.actions = []
        self.terminated = []
        self.truncated = []
        self.success, self.fail, self.rewards = None, None, None
        if load_count == -1:
            load_count = len(self.episodes)
        for eps_id in tqdm(range(load_count)):
            eps = self.episodes[eps_id]
            if success_only:
                assert "success" in eps, "episodes in this dataset do not have the success attribute, cannot load dataset with success_only=True"
                if not eps["success"]:
                    continue
            trajectory = self.data[f"traj_{eps['episode_id']}"]
            trajectory = load_h5_data(trajectory)
            eps_len = len(trajectory["actions"])

            # exclude the final observation as most learning workflows do not use it
            obs = common.index_dict_array(trajectory["obs"], slice(eps_len))
            if eps_id == 0:
                self.obs = obs
            else:
                self.obs = common.append_dict_array(self.obs, obs)

            self.actions.append(trajectory["actions"])
            self.terminated.append(trajectory["terminated"])
            self.truncated.append(trajectory["truncated"])

            # handle data that might optionally be in the trajectory
            if "rewards" in trajectory:
                if self.rewards is None:
                    self.rewards = [trajectory["rewards"]]
                else:
                    self.rewards.append(trajectory["rewards"])
            if "success" in trajectory:
                if self.success is None:
                    self.success = [trajectory["success"]]
                else:
                    self.success.append(trajectory["success"])
            if "fail" in trajectory:
                if self.fail is None:
                    self.fail = [trajectory["fail"]]
                else:
                    self.fail.append(trajectory["fail"])

        self.actions = np.vstack(self.actions)
        self.terminated = np.concatenate(self.terminated)
        self.truncated = np.concatenate(self.truncated)

        if self.rewards is not None:
            self.rewards = np.concatenate(self.rewards)
        if self.success is not None:
            self.success = np.concatenate(self.success)
        if self.fail is not None:
            self.fail = np.concatenate(self.fail)

        def remove_np_uint16(x: Union[np.ndarray, dict]):
            if isinstance(x, dict):
                for k in x.keys():
                    x[k] = remove_np_uint16(x[k])
                return x
            else:
                if x.dtype == np.uint16:
                    return x.astype(np.int32)
                return x

        # uint16 dtype is used to conserve disk space and memory
        # you can optimize this dataset code to keep it as uint16 and process that
        # dtype of data yourself. for simplicity we simply cast to a int32 so
        # it can automatically be converted to torch tensors without complaint
        self.obs = remove_np_uint16(self.obs)

        if device is not None:
            self.actions = sapien_utils.to_tensor(self.actions, device=device)
            self.obs = sapien_utils.to_tensor(self.obs, device=device)
            self.terminated = sapien_utils.to_tensor(self.terminated, device=device)
            self.truncated = sapien_utils.to_tensor(self.truncated, device=device)
            if self.rewards is not None:
                self.rewards = sapien_utils.to_tensor(self.rewards, device=device)
            if self.success is not None:
                self.success = sapien_utils.to_tensor(self.terminated, device=device)
            if self.fail is not None:
                self.fail = sapien_utils.to_tensor(self.truncated, device=device)
```

----------------------------------------

TITLE: Accessing Batched Actor State Data in ManiSkill (Python)
DESCRIPTION: This snippet shows how to access the state information of an actor object (like `self.obj`) created in ManiSkill. It highlights that properties like `pose.p` (position), `pose.q` (quaternion), and `linear_velocity` provide batched data across all parallel environments, with shapes indicating the number of environments (`N`). This data is useful for defining task logic, observations, and rewards.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_4

LANGUAGE: python
CODE:
```
self.obj.pose.p # batched positions of shape (N, 3)
self.obj.pose.q # batched quaternions of shape (N, 4)
self.obj.linear_velocity # batched velocities of shape (N, 3)
```

----------------------------------------

TITLE: Defining/Registering Task Class in ManiSkill (Python)
DESCRIPTION: This snippet shows the basic structure for defining a custom task class in ManiSkill. It inherits from `BaseEnv` and uses the `@register_env` decorator to register the task with a unique ID (e.g., "PushCube-v1") and specify a maximum episode length. The `__init__` method ensures proper initialization by calling the parent class constructor. This requires importing necessary modules from `sapien` and `mani_skill`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_0

LANGUAGE: python
CODE:
```
import sapien
from mani_skill.utils import sapien_utils, common
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.registration import register_env

@register_env("PushCube-v1", max_episode_steps=50)
class PushCubeEnv(BaseEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
```

----------------------------------------

TITLE: Running GPU Parallel Simulation with Multiple Environments (Python)
DESCRIPTION: This snippet shows how to enable GPU parallel simulation in ManiSkill by setting `num_envs` to a value greater than 1 when creating the environment using `gym.make`. It demonstrates that the observation and action spaces, as well as the data returned by `step` and `reset`, become batched (shape `(num_envs, ...)`) and are torch tensors. This requires a CUDA-enabled GPU to leverage the parallelization.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_3

LANGUAGE: python
CODE:
```
import gymnasium as gym
import mani_skill.envs

env = gym.make(
    "PickCube-v1",
    obs_mode="state",
    control_mode="pd_joint_delta_pos",
    num_envs=16,
)
print(env.observation_space) # will now have shape (16, ...)
print(env.action_space) # will now have shape (16, ...)
# env.single_observation_space and env.single_action_space provide non batched spaces

obs, _ = env.reset(seed=0) # reset with a seed for determinism
for i in range(200):
    action = env.action_space.sample() # this is batched now
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated | truncated
    print(f"Obs shape: {obs.shape}, Reward shape {reward.shape}, Done shape {done.shape}")
env.close()
```

----------------------------------------

TITLE: Instantiating ManiSkill Task with Specific Robot (Python)
DESCRIPTION: Demonstrates how to instantiate a ManiSkill environment using `gym.make` and specify a non-default robot embodiment like "fetch" for a compatible task such as "PickCube-v1". This shows how to configure which robot(s) are used in the simulation.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_6

LANGUAGE: python
CODE:
```
gym.make("PickCube-v1", robot_uids="fetch")
```

----------------------------------------

TITLE: Evaluating Task Success Condition Python
DESCRIPTION: Shows an example `evaluate` method for the Push Cube task. It calculates the distance between the object's position and the goal region's position using batched `torch` operations and returns a dictionary indicating success if the distance is within the goal radius.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_9

LANGUAGE: python
CODE:
```
class PushCubeEnv(BaseEnv):
    # ...
    def evaluate(self):
        # success is achieved when the cube's xy position on the table is within the
        # goal region's area (a circle centered at the goal region's xy position)
        is_obj_placed = (
            torch.linalg.norm(
                self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1
            )
            < self.goal_radius
        )

        return {
            "success": is_obj_placed,
        }
```

----------------------------------------

TITLE: Installing ManiSkill and Dependencies (Bash)
DESCRIPTION: These commands provide the basic installation steps for ManiSkill and a compatible version of PyTorch using pip. This is the primary method for setting up the ManiSkill library from PyPI.
SOURCE: https://github.com/haosulab/maniskill/blob/main/README.md#_snippet_0

LANGUAGE: Bash
CODE:
```
# install the package
pip install --upgrade mani_skill
# install a version of torch that is compatible with your system
pip install torch
```

----------------------------------------

TITLE: Registering Custom ManiSkill Task Environment - Python
DESCRIPTION: Registers a custom environment class with a unique ID and version. This allows users to create the environment using its string ID and defines a recommended maximum number of episode steps. The ID should generally match the file name.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/contributing/tasks.md#_snippet_0

LANGUAGE: python
CODE:
```
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.utils.registration import register_env
@register_env("YourEnvID-v1", max_episode_steps=your_max_eps_steps)
class YourEnv(BaseEnv):
    # ...
```

----------------------------------------

TITLE: Defining Simulation Configurations - ManiSkill - Python
DESCRIPTION: Provides dataclass definitions (GPUMemoryConfig, SceneConfig, DefaultMaterialsConfig, SimConfig) used to structure and configure various aspects of the ManiSkill simulation, including GPU memory allocation, scene physics parameters (gravity, contact, solver), default material properties, spacing between environments, and simulation/control frequencies. Includes default values and docstrings explaining parameters. Requires dataclasses and numpy.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_9

LANGUAGE: python
CODE:
```
@dataclass
class GPUMemoryConfig:
    """A gpu memory configuration dataclass that neatly holds all parameters that configure physx GPU memory for simulation"""

    temp_buffer_capacity: int = 2**24
    """Increase this if you get 'PxgPinnedHostLinearMemoryAllocator: overflowing initial allocation size, increase capacity to at least %.' """
    max_rigid_contact_count: int = 2**19
    """Increase this if you get 'Contact buffer overflow detected'"""
    max_rigid_patch_count: int = (
        2**18
    )  # 81920 is SAPIEN default but most tasks work with 2**18
    """Increase this if you get 'Patch buffer overflow detected'"""
    heap_capacity: int = 2**26
    found_lost_pairs_capacity: int = (
        2**25
    )  # 262144 is SAPIEN default but most tasks work with 2**25
    found_lost_aggregate_pairs_capacity: int = 2**10
    total_aggregate_pairs_capacity: int = 2**10

    def dict(self):
        return {k: v for k, v in asdict(self).items()}


@dataclass
class SceneConfig:
    gravity: np.ndarray = field(default_factory=lambda: np.array([0, 0, -9.81]))
    bounce_threshold: float = 2.0
    sleep_threshold: float = 0.005
    contact_offset: float = 0.02
    rest_offset: float = 0
    solver_position_iterations: int = 15
    solver_velocity_iterations: int = 1
    enable_pcm: bool = True
    enable_tgs: bool = True
    enable_ccd: bool = False
    enable_enhanced_determinism: bool = False
    enable_friction_every_iteration: bool = True
    cpu_workers: int = 0

    def dict(self):
        return {k: v for k, v in asdict(self).items()}

    # cpu_workers=min(os.cpu_count(), 4) # NOTE (stao): use this if we use step_start and step_finish to enable CPU workloads between physx steps.
    # NOTE (fxiang): PCM is enabled for GPU sim regardless.
    # NOTE (fxiang): smaller contact_offset is faster as less contacts are considered, but some contacts may be missed if distance changes too fast
    # NOTE (fxiang): solver iterations 15 is recommended to balance speed and accuracy. If stable grasps are necessary >= 20 is preferred.
    # NOTE (fxiang): can try using more cpu_workers as it may also make it faster if there are a lot of collisions, collision filtering is on CPU
    # NOTE (fxiang): enable_enhanced_determinism is for CPU probably. If there are 10 far apart sub scenes, this being True makes it so they do not impact each other at all


@dataclass
class DefaultMaterialsConfig:
    # note these frictions are same as unity
    static_friction: float = 0.3
    dynamic_friction: float = 0.3
    restitution: float = 0

    def dict(self):
        return {k: v for k, v in asdict(self).items()}


@dataclass
class SimConfig:
    spacing: float = 5
    """Controls the spacing between parallel environments when simulating on GPU in meters. Increase this value
    if you expect objects in one parallel environment to impact objects within this spacing distance"""
    sim_freq: int = 100
    """simulation frequency (Hz)"""
    control_freq: int = 20
    """control frequency (Hz). Every control step (e.g. env.step) contains sim_freq / control_freq physx simulation steps"""
    gpu_memory_config: GPUMemoryConfig = field(default_factory=GPUMemoryConfig)
    scene_config: SceneConfig = field(default_factory=SceneConfig)
    default_materials_config: DefaultMaterialsConfig = field(
        default_factory=DefaultMaterialsConfig
    )

    def dict(self):
        return {k: v for k, v in asdict(self).items()}
```

----------------------------------------

TITLE: Train State-Based SAC on ManiSkill Tasks (bash)
DESCRIPTION: These commands demonstrate how to train state-based Soft Actor Critic (SAC) agents on specific ManiSkill environments, 'PushCube-v1' and 'PickCube-v1'. They specify various training hyperparameters including the number of parallel environments, the update-to-data ratio, the replay buffer size, the total number of timesteps, the evaluation frequency, and the end-effector control mode. Requires the `sac.py` script and a ManiSkill environment setup.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/sac/README.md#_snippet_0

LANGUAGE: bash
CODE:
```
python sac.py --env_id="PushCube-v1" \
  --num_envs=32 --utd=0.5 --buffer_size=500_000 \
  --total_timesteps=500_000 --eval_freq=50_000 --control-mode="pd_ee_delta_pos" 
python sac.py --env_id="PickCube-v1" \
  --num_envs=32 --utd=0.5 --buffer_size=500_000 \
  --total_timesteps=500_000 --eval_freq=50_000 --control-mode="pd_ee_delta_pos" 
```

----------------------------------------

TITLE: Training RFCL Model (Wall-Time Efficient) Bash
DESCRIPTION: This command initiates the training of the RFCL model using a wall-time efficient configuration. It sets environment variables, specifies the environment ID, number of demos (5), random seed, training steps (1M), and the path to the processed dataset. It uses the 'configs/base_sac_ms3.yml' configuration file and enables wandb logging.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rfcl/README.md#_snippet_4

LANGUAGE: bash
CODE:
```
env_id=PickCube-v1
demos=5 # number of demos to train on
seed=42
XLA_PYTHON_CLIENT_PREALLOCATE=false python train.py configs/base_sac_ms3.yml \
  logger.exp_name=rfcl-${env_id}-state-${demos}_motionplanning_demos-${seed}-walltime_efficient logger.wandb=True \
  seed=${seed} train.num_demos=${demos} train.steps=1_000_000 \
  env.env_id=${env_id} \
  train.dataset_path="~/.maniskill/demos/${env_id}/motionplanning/trajectory.state.pd_joint_delta_pos.cpu.h5"
```

----------------------------------------

TITLE: Training RLPD Model (Wall-Time Efficient) - Bash
DESCRIPTION: This bash script sets environment variables and runs the RLPD training script (`train_ms3.py`) using a wall-time efficient configuration. It specifies the task, number of demos, random seed, total training steps, environment ID, and the path to the preprocessed dataset.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_5

LANGUAGE: bash
CODE:
```
env_id=PickCube-v1
demos=1000 # number of demos to train on.
seed=42
XLA_PYTHON_CLIENT_PREALLOCATE=false python train_ms3.py configs/base_rlpd_ms3.yml \
  logger.exp_name="rlpd-${env_id}-state-${demos}_rl_demos-${seed}-walltime_efficient" logger.wandb=True \
  seed=${seed} train.num_demos=${demos} train.steps=200_000 \
  env.env_id=${env_id} \
  train.dataset_path="~/.maniskill/demos/${env_id}/rl/trajectory.state.pd_joint_delta_pos.cpu.h5"
```

----------------------------------------

TITLE: Loading Objects from MJCF ManiSkill Python
DESCRIPTION: Explains how to load both actors and articulations defined in an MJCF file using the `create_mjcf_loader`. The `parse` method processes the file, returning a dictionary containing lists of generated articulation and actor builders.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_6

LANGUAGE: python
CODE:
```
def _load_scene(self, options):
    loader = scene.create_mjcf_loader()
    builders = loader.parse(str(mjcf_path))
    articulation_builders = builders["articulation_builders"]
    actor_builders = builders["actor_builders"]
```

----------------------------------------

TITLE: Loading Articulation from URDF ManiSkill Python
DESCRIPTION: Demonstrates loading an articulated object from a URDF file using `create_urdf_loader`. The `parse` method reads the URDF, and the resulting builders are accessed. It then shows selecting the first articulation builder, setting its initial pose, and building it.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_4

LANGUAGE: python
CODE:
```
def _load_scene(self, options):
    loader = scene.create_urdf_loader()
    # the .parse function can also parse multiple articulations
    # actors and cameras but we only use the articulations
    articulation_builders = loader.parse(str(urdf_path))["articulation_builders"]
    builder = articulation_builders[0]
    # choose a reasonable initial pose that doesn't intersect other objects
    # this matters a lot for articulations in GPU sim or else simulation bugs can occur
    builder.initial_pose = sapien.Pose(p=[0, 0, 0.5])
    builder.build(name="my_articulation")
```

----------------------------------------

TITLE: Augmenting State Observations in ManiSkill (Python)
DESCRIPTION: Implements the `_get_obs_extra` method to add extra data to the observation dictionary. It includes the TCP (Tool Center Point) pose and conditionally adds ground-truth object and goal poses if the observation mode requests state information (`self.obs_mode_struct.use_state`). This function takes the `info` dictionary generated by the `evaluate` function as input.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_10

LANGUAGE: python
CODE:
```
class PushCubeEnv(BaseEnv):
    # ...
    def _get_obs_extra(self, info: Dict):
        # some useful observation info for solving the task includes the pose of the tcp (tool center point) which is the point between the
        # grippers of the robot
        obs = dict(
            tcp_pose=self.agent.tcp.pose.raw_pose,
        )
        if self.obs_mode_struct.use_state:
            # if the observation mode requests to use state, we provide ground truth information about where the cube is.
            # for visual observation modes one should rely on the sensed visual data to determine where the cube is
            obs.update(
                goal_pos=self.goal_region.pose.p,
                obj_pose=self.obj.pose.raw_pose,
            )
        return obs
```

----------------------------------------

TITLE: Training Visual (RGB) PPO Policies (Bash)
DESCRIPTION: Executes the `ppo_rgb.py` script to train visual (RGB) based PPO policies on different ManiSkill environments. Each command provides distinct configurations for the specified task, including number of environments, update epochs, minibatches, total timesteps, and other hyperparameters like gamma and GAE lambda for `AnymalC-Reach-v1`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/ppo/README.md#_snippet_3

LANGUAGE: Bash
CODE:
```
python ppo_rgb.py --env_id="PushCube-v1" \
  --num_envs=256 --update_epochs=8 --num_minibatches=8 \
  --total_timesteps=1_000_000 --eval_freq=10 --num-steps=20
```

LANGUAGE: Bash
CODE:
```
python ppo_rgb.py --env_id="PickCube-v1" \
  --num_envs=256 --update_epochs=8 --num_minibatches=8 \
  --total_timesteps=10_000_000
```

LANGUAGE: Bash
CODE:
```
python ppo_rgb.py --env_id="AnymalC-Reach-v1" \
  --num_envs=256 --update_epochs=8 --num_minibatches=32 \
  --total_timesteps=10_000_000 --num-steps=200 --num-eval-steps=200 \
  --gamma=0.99 --gae_lambda=0.95
```

----------------------------------------

TITLE: Defining Normalized Dense Reward in ManiSkill (Python)
DESCRIPTION: Implements the optional `compute_normalized_dense_reward` method, which is the default reward function used by `env.step`. It typically calls `compute_dense_reward` and normalizes the result by the maximum possible reward value, often beneficial for Reinforcement Learning algorithms. If not implemented, dense reward modes are not supported.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_12

LANGUAGE: python
CODE:
```
class PushCubeEnv(BaseEnv):
    # ...
    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: Dict):
        # this should be equal to compute_dense_reward / max possible reward
        max_reward = 3.0
        return self.compute_dense_reward(obs=obs, action=action, info=info) / max_reward
```

----------------------------------------

TITLE: Applying Per-Environment Randomizations to Merged Actor/Link Components in Python
DESCRIPTION: This snippet shows how to iterate through the individual components (`_objs`) of a merged actor or link to apply per-environment randomizations. It demonstrates modifying physical properties like mass and friction, and visual properties like base color, emphasizing the need to use `_batched_episode_rng` for reproducibility.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_6

LANGUAGE: python
CODE:
```
import numpy as np
from sapien.physx import PhysxRigidBodyComponent
from sapien.render import RenderBodyComponent

def _load_scene(self, options: dict):
    # ... other code for loading objects
    # only works on a merged actor/link as created in the example code above 
    # or else the changes below will be shared across all objects in parallel environments
    # due to shared material optimizations
    actor: Actor | Link 
    for i, obj in enumerate(actor._objs):
        # modify the i-th object which is in parallel environment i
        
        # modifying physical properties e.g. randomizing mass from 0.1 to 1kg
        rigid_body_component: PhysxRigidBodyComponent = obj.entity.find_component_by_type(PhysxRigidBodyComponent)
        if rigid_body_component is not None:
            # note the use of _batched_episode_rng instead of torch.rand. _batched_episode_rng helps ensure reproducibility in parallel environments.
            rigid_body_component.mass = self._batched_episode_rng[i].uniform(low=0.1, high=1)
        
        # modifying per collision shape properties such as friction values
        for shape in obj.collision_shapes:
            shape.physical_material.dynamic_friction = self._batched_episode_rng[i].uniform(low=0.1, high=0.3)
            shape.physical_material.static_friction = self._batched_episode_rng[i].uniform(low=0.1, high=0.3)
            shape.physical_material.restitution = self._batched_episode_rng[i].uniform(low=0.1, high=0.3)
        
        render_body_component: RenderBodyComponent = obj.find_component_by_type(RenderBodyComponent)
        for render_shape in render_body_component.render_shapes:
            for part in render_shape.parts:
                # you can change color, use texture files etc.
                part.material.set_base_color(self._batched_episode_rng[i].uniform(low=0., high=1., size=(3, )).tolist() + [1])
                # note that textures must use the sapien.render.RenderTexture2D 
                # object which allows passing a texture image file path
                part.material.set_base_color_texture(None)
                part.material.set_normal_texture(None)
                part.material.set_emission_texture(None)
                part.material.set_transmission_texture(None)
                part.material.set_metallic_texture(None)
                part.material.set_roughness_texture(None)
```

----------------------------------------

TITLE: Defining Dense Reward Function in ManiSkill (Python)
DESCRIPTION: Implements the optional `compute_dense_reward` method to calculate a task-specific dense reward based on the current observation, action, and info dictionary. The actual reward calculation logic is task-dependent and should be implemented here. This method is used by the normalized reward function or when using the "dense" reward mode.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_11

LANGUAGE: python
CODE:
```
class PushCubeEnv(BaseEnv):
    # ...
    def compute_dense_reward(self, obs: Any, action: Array, info: Dict):
        # ...
        return reward
```

----------------------------------------

TITLE: Recording Single Environment Episodes with Wrapper Python
DESCRIPTION: Demonstrates how to use the recommended `RecordEpisode` wrapper with a single Gymnasium environment (`num_envs=1`) in ManiSkill. It shows environment creation, wrapping with recording options (output directory, saving trajectory and video), resetting, and stepping through the simulation while saving output on environment reset.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/wrappers/record.md#_snippet_0

LANGUAGE: python
CODE:
```
import mani_skill.envs
import gymnasium as gym
from mani_skill.utils.wrappers.record import RecordEpisode
env = gym.make("PickCube-v1", num_envs=1, render_mode="rgb_array")
env = RecordEpisode(env, output_dir="videos", save_trajectory=True, trajectory_name="trajectory", save_video=True, video_fps=30)
env.reset()
for _ in range(200):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        env.reset()
```

----------------------------------------

TITLE: Loading Actor from Dataset ManiSkill Python
DESCRIPTION: Demonstrates how to load an actor from a pre-defined dataset (like YCB) using the `get_actor_builder` utility function. It shows setting an initial pose for the object and then building it into the scene with a specified name.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_0

LANGUAGE: python
CODE:
```
import sapien
from mani_skill.utils.building import actors
def _load_scene(self, options):
    builder = actors.get_actor_builder(
        self.scene,
        id=f"ycb:{model_id}",
    )
    # choose a reasonable initial pose that doesn't intersect other objects
    builder.initial_pose = sapien.Pose(p=[0, 0, 0.5])
    builder.build(name="object")
```

----------------------------------------

TITLE: Randomizing Robot Joint Properties Per-Environment in Python
DESCRIPTION: This code illustrates how to randomize joint drive and friction properties for each parallel environment in ManiSkill. It iterates through the robot's joints and then through the individual environment-specific joint components (`_objs`) to set properties like stiffness, damping, force limit, and friction.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_7

LANGUAGE: python
CODE:
```
def _load_scene(self, options: dict):
    for joint in self.agent.robot.joints:
        for obj in joint._objs:
            obj.set_drive_properties(stiffness=1000, damping=100, force_limit=1000)
            obj.set_friction(friction=0.5)
```

----------------------------------------

TITLE: Configuring Sensor Cameras in ManiSkill (Python)
DESCRIPTION: Implements the `_default_sensor_configs` property to register `CameraConfig` objects that define cameras used for generating actual environment observations (e.g., RGB-D images). It returns a list of `CameraConfig` objects, specifying properties like name, pose (often set using `sapien_utils.look_at`), resolution, FOV, and clipping planes.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_13

LANGUAGE: python
CODE:
```
from mani_skill.sensors.camera import CameraConfig
class PushCubeEnv(BaseEnv):
    # ...
    @property
    def _default_sensor_configs(self):
        # registers one 128x128 camera looking at the robot, cube, and target
        # a smaller sized camera will be lower quality, but render faster
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [
            CameraConfig("base_camera", pose=pose, width=128, height=128, fov=np.pi / 2, near=0.01, far=100)
        ]
```

----------------------------------------

TITLE: Randomizing Camera Pose Config in ManiSkill (Python)
DESCRIPTION: This Python code snippet demonstrates how to randomize camera poses across parallel environments by modifying the `_default_sensor_configs` property of a custom task class. It shows how to generate batched random poses using `torch` and ManiSkill/Sapien utilities and assign them to the `pose` argument of a `CameraConfig`. This method randomizes the configuration only during task reconfiguration.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_0

LANGUAGE: python
CODE:
```
import torch
from mani_skill.envs.utils import randomization
from mani_skill.utils import sapien_utils

class MyCustomTask(BaseEnv):
    # ...
    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        pose = Pose.create(pose)
        pose = pose * Pose.create_from_pq(
            p=torch.rand((self.num_envs, 3)) * 0.05 - 0.025,
            q=randomization.random_quaternions(
                n=self.num_envs, device=self.device, bounds=(-np.pi / 24, np.pi / 24)
            ),
        )
        return [CameraConfig("base_camera", pose=pose, width=128, height=128, fov=np.pi / 2, near=0.01, far=100)]
```

----------------------------------------

TITLE: Recording Vectorized Environment Episodes with Wrapper Python
DESCRIPTION: Illustrates the use of the `RecordEpisode` wrapper with a vectorized Gymnasium environment (`num_envs=N`) in ManiSkill. It configures the wrapper to save videos of a fixed length (`max_steps_per_video`) and wraps the environment with `ManiSkillVectorEnv` for auto-resetting, then steps through the simulation.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/wrappers/record.md#_snippet_1

LANGUAGE: python
CODE:
```
import mani_skill.envs
import gymnasium as gym
from mani_skill.utils.wrappers.record import RecordEpisode
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
N = 4
env = gym.make("PickCube-v1", num_envs=N, render_mode="rgb_array")
env = RecordEpisode(env, output_dir="videos", save_trajectory=True, trajectory_name="trajectory", max_steps_per_video=50, video_fps=30)
env = ManiSkillVectorEnv(env, auto_reset=True) # adds auto reset
env.reset()
for _ in range(200):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

----------------------------------------

TITLE: Evaluating Policy on GPU Vectorized ManiSkill Python
DESCRIPTION: Provides the recommended setup and loop for fair policy evaluation using GPU-accelerated ManiSkill vectorized environments. It configures the environment to disable partial resets and record metrics, stepping through until all environments truncate simultaneously and then aggregating metrics from completed episodes.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/reinforcement_learning/setup.md#_snippet_3

LANGUAGE: python
CODE:
```
import gymnasium as gym
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from collections import defaultdict
import torch
env_id = "PushCube-v1"
num_eval_envs = 64
env_kwargs = dict(obs_mode="state") # modify your env_kwargs here
eval_envs = gym.make(env_id, num_envs=num_eval_envs, reconfiguration_freq=1, **env_kwargs)
# add any other wrappers here
eval_envs = ManiSkillVectorEnv(eval_envs, ignore_terminations=True, record_metrics=True)

# evaluation loop, which will record metrics for complete episodes only
obs, _ = eval_envs.reset(seed=0)
eval_metrics = defaultdict(list)
for _ in range(400):
    action = eval_envs.action_space.sample() # replace with your policy action
    obs, rew, terminated, truncated, info = eval_envs.step(action)
    # note as there are no partial resets, truncated is True for all environments at the same time
    if truncated.any():
        for k, v in info["final_info"]["episode"].items():
            eval_metrics[k].append(v.float())
for k in eval_metrics.keys():
    print(f"{k}_mean: {torch.mean(torch.stack(eval_metrics[k])).item()}")
```

----------------------------------------

TITLE: Downloading ManiSkill Demonstrations (Bash)
DESCRIPTION: This bash command uses the ManiSkill utility to download the raw, minimized demonstration data for a specific environment ID. This data is compressed and does not contain observation data, requiring further processing for imitation learning.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/learning_from_demos/setup.md#_snippet_0

LANGUAGE: bash
CODE:
```
python -m mani_skill.utils.download_demo "PickCube-v1"
```

----------------------------------------

TITLE: Creating Pose Objects in ManiSkill Python
DESCRIPTION: Provides two ways to create a `Pose` object in ManiSkill: from a raw 7-dimensional tensor (`raw_pose`) or from separate position (`p`) and quaternion (`q`) tensors/arrays, highlighting the batched convenience feature of `create_from_pq`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_7

LANGUAGE: python
CODE:
```
Pose.create(raw_pose)
Pose.create_from_pq(p=p, q=q)
```

----------------------------------------

TITLE: Initializing Episode and Randomizing Pose Python
DESCRIPTION: Implements the `_initialize_episode` method using batched `torch` operations. It shows how to initialize the scene builder, generate random 2D positions for a cube, create a `Pose` object, and set the object's pose for a batch of environments undergoing reset.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_6

LANGUAGE: python
CODE:
```
from mani_skill.utils.structs.pose import Pose
import torch
class PushCubeEnv(BaseEnv):
    # ...
    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        # using torch.device context manager to auto create tensors 
        # on CPU/CUDA depending on self.device, the device the env runs on
        with torch.device(self.device):
            b = len(env_idx)
            # use the TableSceneBuilder to init all objects in that scene builder
            self.table_scene.initialize(env_idx)

            # here is randomization code that randomizes the x, y position 
            # of the cube we are pushing in the range [-0.1, -0.1] to [0.1, 0.1]
            p = torch.zeros((b, 3))
            p[..., :2] = torch.rand((b, 2)) * 0.2 - 0.1
            p[..., 2] = self.cube_half_size
            q = [1, 0, 0, 0]
            obj_pose = Pose.create_from_pq(p=p, q=q)
            self.obj.set_pose(obj_pose)
```

----------------------------------------

TITLE: Flattening Dictionary Action Space (Python)
DESCRIPTION: This example shows how to use the `FlattenActionSpaceWrapper` to transform a dictionary action space, often found in multi-agent or complex environments, into a single flat array space. This simplification allows controlling multiple components or agents with a single vectorized action.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/wrappers/flatten.md#_snippet_1

LANGUAGE: python
CODE:
```
import mani_skill.envs
from mani_skill.utils.wrappers import FlattenActionSpaceWrapper
import gymnasium as gym

env = gym.make("TwoRobotStackCube-v1")
print(env.action_space)
# Dict('panda-0': Box(-1.0, 1.0, (8,), float32), 'panda-1': Box(-1.0, 1.0, (8,), float32)))
env = FlattenActionSpaceWrapper(env)
print(env.action_space)
# Box(-1.0, 1.0, (16,), float32)
```

----------------------------------------

TITLE: Replaying Saved Evaluation Trajectories (Bash)
DESCRIPTION: Uses the `mani_skill.trajectory.replay_trajectory` module to replay a saved trajectory from an evaluation run. It takes the path to the trajectory files (.h5/.json), enables environment state-based replay, sets the shader for rendering, and configures video saving and error handling.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/ppo/README.md#_snippet_5

LANGUAGE: Bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path=path/to/trajectory.h5 --use-env-states --shader="rt-fast" \
  --save-video --allow-failure -o "none"
```

----------------------------------------

TITLE: Wrapping ManiSkill for Vector Gym API Python
DESCRIPTION: Illustrates how to apply the `ManiSkillVectorEnv` wrapper to a batched ManiSkill environment (`num_envs > 1`) to expose the gymnasium `VectorEnv` interface. This allows using algorithms designed for `gym.vector.VectorEnv` seamlessly, although the outputs remain batched torch tensors on the GPU for efficiency.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/reinforcement_learning/setup.md#_snippet_2

LANGUAGE: python
CODE:
```
import mani_skill.envs
import gymnasium as gym
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
N = 4
env = gym.make("PickCube-v1", num_envs=N)
env = ManiSkillVectorEnv(env, auto_reset=True, ignore_terminations=False)
env.action_space # shape (N, D)
env.single_action_space # shape (D, )
env.observation_space # shape (N, ...)
env.single_observation_space # shape (...)
env.reset()
obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
# obs (N, ...), rew (N, ), terminated (N, ), truncated (N, )
```

----------------------------------------

TITLE: Retrieving Item from ManiSkill Dataset (Python)
DESCRIPTION: Implements the `__getitem__` method for the dataset, enabling indexing by timestep. It retrieves the observation, action, termination, and truncation status for the specified index, converting them to tensors if a device was specified during initialization. Optionally includes reward, success, and fail status if available in the data.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_8

LANGUAGE: python
CODE:
```
    def __getitem__(self, idx):
        action = sapien_utils.to_tensor(self.actions[idx], device=self.device)
        obs = common.index_dict_array(self.obs, idx, inplace=False)

        res = dict(
            obs=obs,
            action=action,
            terminated=self.terminated[idx],
            truncated=self.truncated[idx],
        )
        if self.rewards is not None:
            res.update(reward=self.rewards[idx])
        if self.success is not None:
            res.update(success=self.success[idx])
        if self.fail is not None:
            res.update(fail=self.fail[idx])
        return res
```

----------------------------------------

TITLE: Creating Camera Mount Actor in ManiSkill Scene (Python)
DESCRIPTION: This Python code snippet shows how to create a simple kinematic actor within the `_load_scene` method of a ManiSkill task. This actor serves as a mount point for a camera, allowing the camera's world pose to be controlled by moving the mount actor during episode initialization rather than just during reconfiguration. The actor is built without visual or collision shapes.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_2

LANGUAGE: python
CODE:
```
def _load_scene(self, options: dict):
    # ... your loading code
    self.cam_mount = self.scene.create_actor_builder().build_kinematic("camera_mount")
```

----------------------------------------

TITLE: Creating ManiSkill Env with Global Camera Category Overrides (Python)
DESCRIPTION: This snippet demonstrates how to create a ManiSkill environment using `gym.make` and provide configuration overrides that apply to all cameras within specific categories: sensor cameras, human render cameras, and the viewer camera. It shows how to change size, shader, and field of view for entire groups.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/sensors.md#_snippet_0

LANGUAGE: python
CODE:
```
gym.make("PickCube-v1",
  sensor_configs=dict(width=320, height=240),
  human_render_camera_configs=dict(shader_pack="rt"),
  viewer_camera_configs=dict(fov=1),
)
```

----------------------------------------

TITLE: Loading Articulation from Dataset ManiSkill Python
DESCRIPTION: Illustrates how to load an articulated object from a built-in dataset (like Partnet Mobility) using the `get_articulation_builder` utility. It includes setting a recommended initial pose and building the articulation into the simulation.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_2

LANGUAGE: python
CODE:
```
from mani_skill.utils.building import articulations
def _load_scene(self, options):
    builder = articulations.get_articulation_builder(
        self.scene, f"partnet-mobility:{model_id}"
    )
    # choose a reasonable initial pose that doesn't intersect other objects
    # this matters a lot for articulations in GPU sim or else simulation bugs can occur
    builder.inital_pose = sapien.Pose(p=[0, 0, 0.5])
    builder.build(name="object")
```

----------------------------------------

TITLE: Initializing ManiSkill Env with Demo Metadata (Python)
DESCRIPTION: This Python snippet demonstrates how to recreate a ManiSkill environment and reset it to the state used for a demonstration episode. It uses the `env_info` and `episodes` fields from the demonstration's JSON metadata file to call `gym.make` and `env.reset` with the appropriate arguments (`env_kwargs` and `reset_kwargs`). Requires the ManiSkill library and gymnasium installed.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_1

LANGUAGE: python
CODE:
```
env = gym.make(env_info["env_id"], **env_info["env_kwargs"])
episode = env_info["episodes"][0] # picks the first
env.reset(**episode["reset_kwargs"])
```

----------------------------------------

TITLE: Initializing Batched ManiSkill Environment Python
DESCRIPTION: Demonstrates the default behavior of a ManiSkill environment created with `num_envs > 1`. The environment returns batched observations, rewards, and termination signals, and expects batched actions. This is the standard way to use ManiSkill for training with multiple parallel environments.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/reinforcement_learning/setup.md#_snippet_0

LANGUAGE: python
CODE:
```
import mani_skill.envs
import gymnasium as gym
N = 4
env = gym.make("PickCube-v1", num_envs=N)
env.action_space # shape (N, D)
env.observation_space # shape (N, ...)
env.reset()
obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
# obs (N, ...), rew (N, ), terminated (N, ), truncated (N, )
```

----------------------------------------

TITLE: Flattening Dictionary Observation Space (Python)
DESCRIPTION: This snippet demonstrates how to use the `FlattenObservationWrapper` to convert a Gymnasium environment's dictionary-based observation space into a flat NumPy array space. This is a common operation required by many reinforcement learning algorithms that expect vectorized inputs.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/wrappers/flatten.md#_snippet_0

LANGUAGE: python
CODE:
```
import mani_skill.envs
from mani_skill.utils.wrappers import FlattenObservationWrapper
import gymnasium as gym

env = gym.make("PickCube-v1", obs_mode="state_dict")
print(env.observation_space)
# Dict('agent': Dict('qpos': Box(-inf, inf, (1, 9), float32), 'qvel': Box(-inf, inf, (1, 9), float32)), 'extra': Dict('is_grasped': Box(False, True, (1,), bool), 'tcp_pose': Box(-inf, inf, (1, 7), float32), 'goal_pos': Box(-inf, inf, (1, 3), float32), 'obj_pose': Box(-inf, inf, (1, 7), float32), 'tcp_to_obj_pos': Box(-inf, inf, (1, 3), float32), 'obj_to_goal_pos': Box(-inf, inf, (1, 3), float32)))
env = FlattenObservationWrapper(env)
print(env.observation_space)
# Box(-inf, inf, (1, 42), float32)
```

----------------------------------------

TITLE: Downloading ManiSkill Demos Shell
DESCRIPTION: This shell command runs a Python module within the ManiSkill library to download expert demonstrations for a specified environment. Substitute `<env_id>` with the appropriate identifier for the ManiSkill task whose demonstrations you wish to download.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/tasks/index.md#_snippet_1

LANGUAGE: Shell
CODE:
```
python -m mani_skill.utils.download_demo <env_id>
```

----------------------------------------

TITLE: Mounting Camera to Actor in ManiSkill Config (Python)
DESCRIPTION: This Python code snippet demonstrates how to configure a `CameraConfig` to be mounted onto a specific actor (created previously, e.g., in `_load_scene`). By setting the `mount` argument, the camera's world pose becomes relative to the mount actor's pose, enabling pose randomization during episode resets by manipulating the mount actor's pose. The `pose` argument in `CameraConfig` now represents the local pose relative to the mount.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_3

LANGUAGE: python
CODE:
```
import sapien
from mani_skill.sensors.camera import CameraConfig
class MyCustomTask(BaseEnv):
    # ...
    @property
    def _default_sensor_configs(self):
        return [
            CameraConfig(
                "base_camera", pose=sapien.Pose(), width=128, height=128, 
                fov=np.pi / 2, near=0.01, far=100, 
                mount=self.cam_mount
            )
        ]
```

----------------------------------------

TITLE: Evaluating ManiSkill Policies with GPU VectorEnv (Python)
DESCRIPTION: This Python script demonstrates how to set up and run an evaluation loop for policies using GPU-accelerated vectorized ManiSkill environments. It configures the environment for fair benchmarking by disabling partial resets, randomizing objects on reset, and recording detailed episode metrics.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/learning_from_demos/setup.md#_snippet_1

LANGUAGE: python
CODE:
```
import gymnasium as gym
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
env_id = "PushCube-v1"
num_eval_envs = 64
env_kwargs = dict(obs_mode="state") # modify your env_kwargs here
eval_envs = gym.make(env_id, num_envs=num_eval_envs, reconfiguration_freq=1, **env_kwargs)
# add any other wrappers here
eval_envs = ManiSkillVectorEnv(eval_envs, ignore_terminations=True, record_metrics=True)

# evaluation loop, which will record metrics for complete episodes only
obs, _ = eval_envs.reset(seed=0)
eval_metrics = defaultdict(list)
for _ in range(400):
    action = eval_envs.action_space.sample() # replace with your policy action
    obs, rew, terminated, truncated, info = eval_envs.step(action)
    # note as there are no partial resets, truncated is True for all environments at the same time
    if truncated.any():
        for k, v in info["final_info"]["episode"].items():
            eval_metrics[k].append(v.float())
for k in eval_metrics.keys():
    print(f"{k}_mean: {torch.mean(torch.stack(eval_metrics[k])).item()}")
```

----------------------------------------

TITLE: Creating Articulation Builder ManiSkill Python
DESCRIPTION: Provides the code snippet for initiating the process of building a custom articulation from scratch. It shows how to obtain an `ArticulationBuilder` instance from the scene, which is required before defining the links and joints using the SAPIEN API.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_3

LANGUAGE: python
CODE:
```
def _load_scene(self, options):
    builder = self.scene.create_articulation_builder()
```

----------------------------------------

TITLE: Visualizing Sensor Output in ManiSkill (Python)
DESCRIPTION: Demonstrates how to initialize a ManiSkill environment with `render_mode="sensors"` to visualize the output of registered sensor cameras. After resetting the environment and calling `env.render()`, the resulting image data is displayed using `matplotlib.pyplot.imshow` for debugging camera placement and configuration.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_15

LANGUAGE: python
CODE:
```
import matplotlib.pyplot as plt
import gymnasium as gym

env = gym.make(env_id=your_env_id, render_mode="sensors")
env.reset()
img = env.render()
plt.imshow(img)
plt.show()
```

----------------------------------------

TITLE: Applying External Force to Actor (Python)
DESCRIPTION: This code snippet demonstrates how to apply an external force to an `Actor` object within a ManiSkill simulation. It uses the `apply_force` method of the `actor` object, taking a PyTorch tensor representing the force vector as input. This is typically used for external perturbation randomization. Requires a valid `actor` object and PyTorch.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_11

LANGUAGE: python
CODE:
```
# apply upwards force of 10 newtons
actor.apply_force(force=torch.tensor([0, 0, 10.0]))
```

----------------------------------------

TITLE: Running GPU Simulation Benchmarking (Bash)
DESCRIPTION: These command-line examples show how to execute the `gpu_sim` benchmarking script provided in ManiSkill to measure parallel simulation and rendering performance. They demonstrate running simulations with a specified number of environments (`--num-envs`), enabling different observation modes like RGB-D (`--obs-mode="rgbd"`), and saving a video of the visual observations from multiple cameras (`--save-video`).
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_4

LANGUAGE: bash
CODE:
```
# to benchmark the parallelized simulation, you can run
python -m mani_skill.examples.benchmarking.gpu_sim --num-envs=1024
# to try out the parallelized rendering, you can run
# rendering RGB + Depth data from all cameras
python -m mani_skill.examples.benchmarking.gpu_sim --num-envs=64 --obs-mode="rgbd"
# directly save 64 videos of the visual observations put into one video
python -m mani_skill.examples.benchmarking.gpu_sim --num-envs=64 --save-video
```

----------------------------------------

TITLE: Example ManiSkill Environment State Dictionary (Python)
DESCRIPTION: This snippet shows the typical dictionary structure returned by the `env.get_state_dict()` method in ManiSkill. It contains nested dictionaries for "actors" and "articulations", where keys are entity IDs and values are NumPy arrays representing their states. This structure is relevant for understanding how environment state data is organized both when retrieved from an active environment and when stored in the trajectory HDF5 file.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_2

LANGUAGE: python
CODE:
```
env_state = env.get_state_dict()
"""
env_state = {
  "actors": {
    "actor_id": [...numpy_actor_state...],
    ...
  },
  "articulations": {
    "articulation_id": [...numpy_articulation_state...],
    ...
  }
}
"""
```

----------------------------------------

TITLE: Loading Objects into Specific Scene Masks in ManiSkill
DESCRIPTION: Illustrates how to control which parallel sub-scenes an actor is built into by using the `builder.set_scene_idxs` method before calling `builder.build`. This is useful for tasks requiring heterogeneous objects across environments.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_2

LANGUAGE: python
CODE:
```
class MyCustomTask(BaseEnv):
    # ...
    def _load_scene(self, options: dict):
        # sample a list of YCB object IDs for each parallel environment
        model_ids = self._batched_episode_rng.choice(self.all_model_ids)
        for i, model_id in enumerate(model_ids):
            builder, obj_height = build_actor_ycb(
                model_id, self.scene, name=model_id, return_builder=True
            )
            builder.set_scene_idxs([i]) # spawn only in sub-scene i
            actors.append(builder.build(name=f"{model_id}-{i}"))
```

----------------------------------------

TITLE: Run Random Actions Demo with GUI and Fast Ray-Tracing (Bash)
DESCRIPTION: Runs the random action demo for the specified environment with a GUI (`--render-mode="human"`) and enables the faster ray-tracing shader (`--shader="rt-fast"`). This provides more photo-realistic rendering compared to the default shader while maintaining higher performance.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_4

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.demo_random_action -e "ReplicaCAD_SceneManipulation-v1" \
  --render-mode="human" --shader="rt-fast" # faster ray-tracing option but lower quality
```

----------------------------------------

TITLE: Defining Custom Robot Class - ManiSkill Python
DESCRIPTION: Defines a custom robot class `MyPanda` by inheriting the `BaseAgent` class. It assigns a unique string identifier (`uid`) and registers the class, making it available for use within ManiSkill environments. Requires importing necessary ManiSkill and Sapien modules.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_0

LANGUAGE: python
CODE:
```
import sapien
import numpy as np
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import *
from mani_skill.agents.registration import register_agent
@register_agent()
class MyPanda(BaseAgent):
    uid = "my_panda"
```

----------------------------------------

TITLE: Building Scene with TableSceneBuilder Python
DESCRIPTION: Demonstrates how to instantiate and build a `TableSceneBuilder` within the `_load_scene` method of a custom environment class (`PushCubeEnv`) to set up a basic table-top scene with robots.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_5

LANGUAGE: python
CODE:
```
class PushCubeEnv(BaseEnv):
    # ...
    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(
            env=self,
        )
        self.table_scene.build()
        # ...
```

----------------------------------------

TITLE: Processing Env States Data from HDF5 (Python)
DESCRIPTION: This Python snippet demonstrates how to use utility functions from `mani_skill.trajectory.utils` to process environment state data loaded from an HDF5 trajectory file. It shows how to convert the nested dictionary-of-sequences format into a list of state dictionaries (`dict_to_list_of_dicts`) and how to access the state at a specific time step (`index_dict`). This facilitates working with time-series state data similarly to `env.get_state_dict()`. Requires the ManiSkill library.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_3

LANGUAGE: python
CODE:
```
import mani_skill.trajectory.utils as trajectory_utils
env_states = trajectory_utils.dict_to_list_of_dicts(env_states)
# now env_states[i] is the same as the data env.get_state_dict() returned at timestep i
i = 10
env_state_i = trajectory_utils.index_dict(env_states, i)
# now env_state_i is the same as the data env.get_state_dict() returned at timestep i
```

----------------------------------------

TITLE: Capturing Individual Environment Images Manually Python
DESCRIPTION: Shows how to manually capture images from a ManiSkill environment using `env.render_rgb_array()` after each step or reset. The captured images are batched torch tensors on the GPU and would typically need conversion to CPU numpy arrays for saving or further processing.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/wrappers/record.md#_snippet_2

LANGUAGE: python
CODE:
```
import mani_skill.envs
import gymnasium as gym
N = 1
env = gym.make("PickCube-v1", num_envs=N)
images = []
env.reset()
images.append(env.render_rgb_array())
for _ in range(200):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    images.append(env.render_rgb_array())
    # env.render_sensors() # render sensors mode
    # env.render_all() # render all mode
```

----------------------------------------

TITLE: Run Random Actions Demo Headless with Recording (Bash)
DESCRIPTION: Executes the random action demo for the `ReplicaCAD_SceneManipulation-v1` environment without a graphical user interface (headless). It records the simulation using `rgb_array` rendering mode and saves the output video to the specified directory.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_2

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.demo_random_action -e "ReplicaCAD_SceneManipulation-v1" \
  --render-mode="rgb_array" --record-dir="videos" # run headless and save video
```

----------------------------------------

TITLE: Getting Length of ManiSkill Dataset (Python)
DESCRIPTION: Implements the `__len__` method required for PyTorch Datasets. It returns the total number of timesteps loaded across all selected trajectories, which is determined by the size of the concatenated actions array.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_7

LANGUAGE: python
CODE:
```
    def __len__(self):
        return len(self.actions)
```

----------------------------------------

TITLE: Building and Merging Actors for Per-Environment Randomization in Python
DESCRIPTION: This code snippet demonstrates how to create a box actor separately for each parallel environment and then merge them into a single logical object. This process is necessary to enable per-environment physical and visual randomizations, as standard building shares materials across environments.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/domain_randomization.md#_snippet_5

LANGUAGE: python
CODE:
```
def _load_scene(self, options: dict):
    # original code might look like this
    # builder = self.scene.create_actor_builder()
    # builder.add_box_collision(half_size=[0.02] * 3)
    # builder.add_box_visual(half_size=[0.02] * 3, material=sapien.render.RenderMaterial(base_color=[1, 0, 0, 1]))
    # self.object = builder.build(name="object")

    # instead we build each object separately, modify them at a per-environment level, and then merge them together
    objects = []
    for i in range(self.num_envs):
        builder = self.scene.create_actor_builder()
        # make any randomizations here on geometry/shape, visual/physical materials etc.
        builder.add_box_collision(half_size=[0.02] * 3)
        builder.add_box_visual(half_size=[0.02] * 3, material=sapien.render.RenderMaterial(base_color=[1, 0, 0, 1]))
        obj = builder.build(name=f"object_{i}") # build each object separately
        self.remove_from_state_dict_registry(obj) # remove the individual object from environment state
        objects.append(obj)
    self.object = Actor.merge(objects, name="object")
    self.add_to_state_dict_registry(self.object) # add the merged object to environment state so you can use env.set_state_dict and env.get_state_dict
```

----------------------------------------

TITLE: Recursively Load H5 Data into Memory (Python)
DESCRIPTION: A utility function designed to recursively read data from an H5 file or group into memory. It traverses the H5 structure, converting H5 datasets into NumPy arrays while preserving the nested dictionary structure.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_5

LANGUAGE: python
CODE:
```
def load_h5_data(data):
    out = dict()
    for k in data.keys():
        if isinstance(data[k], h5py.Dataset):
            out[k] = data[k][:]
        else:
            out[k] = load_h5_data(data[k])
    return out
```

----------------------------------------

TITLE: Downloading ManiSkill Demonstrations Bash
DESCRIPTION: This command downloads demonstration data for the specified ManiSkill environment, 'PickCube-v1'. The demonstrations are saved locally, typically in the user's .maniskill directory. This is a prerequisite for processing and training.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rfcl/README.md#_snippet_2

LANGUAGE: bash
CODE:
```
python -m mani_skill.utils.download_demo "PickCube-v1"
```

----------------------------------------

TITLE: Installing SAPIEN Wheel from GitHub Releases (Shell)
DESCRIPTION: This snippet determines the current Python version string and then uses pip to install the SAPIEN physics/renderer engine directly from a pre-built wheel file hosted on the SAPIEN GitHub releases page. This is necessary because the full SAPIEN package is not yet available on PyPi for MacOS.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/macos_install.md#_snippet_1

LANGUAGE: Shell
CODE:
```
PY_VERSION=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
pip install https://github.com/haosulab/SAPIEN/releases/download/nightly/sapien-3.0.0.dev20250303+291f6a77-$PY_VERSION-$PY_VERSION-macosx_12_0_universal2.whl
```

----------------------------------------

TITLE: Evaluating ManiSkill Policies with CPU VectorEnv (Python)
DESCRIPTION: This Python script demonstrates how to set up and run an evaluation loop for policies using CPU-based vectorized ManiSkill environments. It wraps the standard Gym environments with `CPUGymWrapper` to ensure fair benchmarking with consistent settings (disabled partial resets, object randomization on reset, metric recording) and collects episode metrics using NumPy.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/learning_from_demos/setup.md#_snippet_2

LANGUAGE: python
CODE:
```
import gymnasium as gym
from mani_skill.utils.wrappers import CPUGymWrapper
env_id = "PickCube-v1"
num_eval_envs = 8
env_kwargs = dict(obs_mode="state") # modify your env_kwargs here
def cpu_make_env(env_id, env_kwargs = dict()):
    def thunk():
        env = gym.make(env_id, reconfiguration_freq=1, **env_kwargs)
        env = CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)
        # add any other wrappers here
        return env
    return thunk
vector_cls = gym.vector.SyncVectorEnv if num_eval_envs == 1 else lambda x : gym.vector.AsyncVectorEnv(x, context="forkserver")
eval_envs = vector_cls([cpu_make_env(env_id, env_kwargs) for _ in range(num_eval_envs)])

# evaluation loop, which will record metrics for complete episodes only
obs, _ = eval_envs.reset(seed=0)
eval_metrics = defaultdict(list)
for _ in range(400):
    action = eval_envs.action_space.sample() # replace with your policy action
    obs, rew, terminated, truncated, info = eval_envs.step(action)
    # note as there are no partial resets, truncated is True for all environments at the same time
    if truncated.any():
        for final_info in info["final_info"]:
            for k, v in final_info["episode"].items():
                eval_metrics[k].append(v)
for k in eval_metrics.keys():
    print(f"{k}_mean: {np.mean(eval_metrics[k])}")
```

----------------------------------------

TITLE: Disabling Passive Force Balancing Controller Python ManiSkill
DESCRIPTION: Demonstrates how to disable automatic passive force balancing for a specific control mode by adding `balance_passive_force=False` to the controller configuration dictionary. This setting is important for robots whose root link is not fixed, such as quadrupeds or humanoids.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_10

LANGUAGE: python
CODE:
```
controller_configs = dict(
    pd_joint_delta_pos=dict(
        arm=arm_pd_joint_delta_pos, gripper=gripper_pd_joint_pos, 
        balance_passive_force=False
    ),
    # ...
)
# ...
```

----------------------------------------

TITLE: Run Interactive Teleoperation Demo (Bash)
DESCRIPTION: Launches an interactive demo tool for teleoperating the Panda robot arm in the `StackCube-v1` environment. It uses a click-and-drag interface for controlling the end-effector position and provides commands for movement ('n') and grasping ('g').
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_12

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.teleoperation.interactive_panda -e "StackCube-v1"
```

----------------------------------------

TITLE: Replaying Evaluation Trajectories from Checkpoint (Bash)
DESCRIPTION: Use this command to evaluate a trained model checkpoint and generate videos of evaluation trajectories. It requires specifying the model size, seed, experiment name, environment ID, control mode (matching training), observation type, enabling video saving, and providing the absolute path to the checkpoint file.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/tdmpc2/README.md#_snippet_4

LANGUAGE: bash
CODE:
```
python evaluate.py model_size=5 seed=1 exp_name=default \ 
  env_id=PushCube-v1 control_mode=pd_ee_delta_pose obs=state \ 
  save_video_local=true checkpoint=/absolute/path/to/checkpoint.pt
```

----------------------------------------

TITLE: PD EE Pose Delta Control Frame Combinations - Python
DESCRIPTION: Defines the possible string configurations for the `frame` property when using delta control with the PD EE Pose controller. These strings specify the coordinate frames used for translating and rotating the end-effector delta actions, such as "root_translation:root_aligned_body_rotation" (the default).
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/controllers.md#_snippet_3

LANGUAGE: python
CODE:
```
# Naming Scheme is <frame>_translation:<frame>_rotation
# The following 4 frame combos are possible
"body_translation:root_aligned_body_rotation",
"root_translation:root_aligned_body_rotation",
"body_translation:body_aligned_body_rotation",
"root_translation:body_aligned_body_rotation",
# This is the default frame combo
"root_translation:root_aligned_body_rotation"
```

----------------------------------------

TITLE: Setting VULKAN_SDK Environment Variable (Shell)
DESCRIPTION: This snippet sets the VULKAN_SDK environment variable to the path where the Vulkan SDK was installed. Users must replace the example path with the actual location of their SDK installation. This variable is required by applications and tools to locate the Vulkan SDK.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/macos_install.md#_snippet_2

LANGUAGE: Shell
CODE:
```
export VULKAN_SDK=~/VulkanSDK/1.3.290.0/macOS # replace this with where the SDK is installed to
```

----------------------------------------

TITLE: Running Click+Drag Teleoperation System (Bash)
DESCRIPTION: This bash command executes the Python script for the interactive click+drag teleoperation system in ManiSkill. It launches the teleoperation interface for the specified environment ID, allowing users to collect demonstration data by controlling the robot with a mouse and keyboard. Requires a valid ManiSkill environment and Python setup.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/data_collection/teleoperation.md#_snippet_0

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.teleoperation.interactive_panda -e "StackCube-v1"
```

----------------------------------------

TITLE: Importing PD EE Pose Controller Config - Python
DESCRIPTION: Imports the `PDEEPoseControllerConfig` class from the ManiSkill library. This class is used to configure the PD EE Pose controller, which enables control of the end-effector's position and orientation using inverse kinematics and a PD controller on the joints. It supports both delta and absolute control modes.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/controllers.md#_snippet_2

LANGUAGE: python
CODE:
```
from mani_skill.agents.controllers import PDEEPoseControllerConfig
```

----------------------------------------

TITLE: Installing ManiSkill Nightly via Pip
DESCRIPTION: This command installs the nightly build of the ManiSkill package, which is updated daily with recent changes, along with a compatible version of the PyTorch library using pip.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_1

LANGUAGE: Bash
CODE:
```
pip install mani_skill-nightly torch
```

----------------------------------------

TITLE: Evaluating Policy on CPU Vectorized ManiSkill Python
DESCRIPTION: Outlines the standard procedure for fair policy evaluation using CPU-based ManiSkill vectorized environments. It uses a factory function to create individual `CPUGymWrapper` instances with evaluation settings and then combines them using gymnasium's `SyncVectorEnv` or `AsyncVectorEnv` for vectorized execution and metric collection.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/reinforcement_learning/setup.md#_snippet_4

LANGUAGE: python
CODE:
```
import gymnasium as gym
from mani_skill.utils.wrappers import CPUGymWrapper
from collections import defaultdict
import numpy as np
env_id = "PickCube-v1"
num_eval_envs = 8
env_kwargs = dict(obs_mode="state") # modify your env_kwargs here
def cpu_make_env(env_id, env_kwargs = dict()):
    def thunk():
        env = gym.make(env_id, reconfiguration_freq=1, **env_kwargs)
        env = CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)
        # add any other wrappers here
        return env
    return thunk
vector_cls = gym.vector.SyncVectorEnv if num_eval_envs == 1 else lambda x : gym.vector.AsyncVectorEnv(x, context="forkserver")
eval_envs = vector_cls([cpu_make_env(env_id, env_kwargs) for _ in range(num_eval_envs)])

# evaluation loop, which will record metrics for complete episodes only
obs, _ = eval_envs.reset(seed=0)
eval_metrics = defaultdict(list)
for _ in range(400):
    action = eval_envs.action_space.sample() # replace with your policy action
    obs, rew, terminated, truncated, info = eval_envs.step(action)
    # note as there are no partial resets, truncated is True for all environments at the same time
    if truncated.any():
        for final_info in info["final_info"]:
            for k, v in final_info["episode"].items():
                eval_metrics[k].append(v)
for k in eval_metrics.keys():
    print(f"{k}_mean: {np.mean(eval_metrics[k])}")
```

----------------------------------------

TITLE: Setting up Python Environment & Installing Core Packages (Shell)
DESCRIPTION: This snippet creates a new conda environment named 'ms3' using Python 3.11, activates the environment, and then installs the 'mani_skill-nightly' package along with 'torch' using pip. This is the initial step for setting up the required Python environment and installing core dependencies.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/macos_install.md#_snippet_0

LANGUAGE: Shell
CODE:
```
conda create -n ms3 "python=3.11" # or use the faster mamba
conda activate ms3
pip install mani_skill-nightly torch
```

----------------------------------------

TITLE: Specifying Robot URDF Path - ManiSkill Python
DESCRIPTION: Shows how to add the `urdf_path` attribute to the custom robot class definition. This attribute specifies the file path to the robot's URDF definition file, which ManiSkill will load to create the robot's articulation and geometry in the simulation scene. Requires a valid URDF file accessible at the specified path.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_2

LANGUAGE: python
CODE:
```
class MyPanda(BaseAgent):
    uid = "my_panda"
    urdf_path = f"path/to/your/robot.urdf"
```

----------------------------------------

TITLE: Training State-Based PPO Policy (Bash)
DESCRIPTION: Executes the `ppo.py` script to train a state-based PPO policy on the `PushCube-v1` environment. It configures training parameters such as the number of environments, update epochs, minibatches, total timesteps, evaluation frequency, and steps per environment interaction.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/ppo/README.md#_snippet_1

LANGUAGE: Bash
CODE:
```
python ppo.py --env_id="PushCube-v1" \
  --num_envs=2048 --update_epochs=8 --num_minibatches=32 \
  --total_timesteps=2_000_000 --eval_freq=10 --num-steps=20
```

----------------------------------------

TITLE: Visualize Multiple Camera Textures (Bash)
DESCRIPTION: Executes a demo script to visualize various camera textures for the `OpenCabinetDrawer-v1` environment. This includes displaying RGB, depth, albedo (base color), and normal maps, showcasing the range of visual data available.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_21

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.demo_vis_textures -e "OpenCabinetDrawer-v1" -o rgb+depth+albedo+normal
```

----------------------------------------

TITLE: Installing Vulkan Utilities on Ubuntu
DESCRIPTION: This command installs utilities for Vulkan, including the `vulkaninfo` tool, which is essential for diagnosing Vulkan installation issues and verifying that the driver and runtime are correctly set up.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_6

LANGUAGE: Bash
CODE:
```
sudo apt-get install vulkan-utils
```

----------------------------------------

TITLE: Flattening RGBD Observation Space (Python)
DESCRIPTION: This snippet demonstrates the `FlattenRGBDObservationWrapper`, which processes environments with RGBD and state observations. It consolidates image channels and state data, resulting in a simpler observation dictionary with 'state', 'rgb', and 'depth' keys, making the vision and state information more accessible.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/wrappers/flatten.md#_snippet_2

LANGUAGE: python
CODE:
```
import mani_skill.envs
from mani_skill.utils.wrappers import FlattenRGBDObservationWrapper
import gymnasium as gym

env = gym.make("PickCube-v1", obs_mode="rgb+depth")
print(env.observation_space)
# Dict('agent': Dict('qpos': Box(-inf, inf, (1, 9), float32), 'qvel': Box(-inf, inf, (1, 9), float32)), 'extra': Dict('is_grasped': Box(False, True, (1,), bool), 'tcp_pose': Box(-inf, inf, (1, 7), float32), 'goal_pos': Box(-inf, inf, (1, 3), float32)), 'sensor_param': Dict('base_camera': Dict('extrinsic_cv': Box(-inf, inf, (1, 3, 4), float32), 'cam2world_gl': Box(-inf, inf, (1, 4, 4), float32), 'intrinsic_cv': Box(-inf, inf, (1, 3, 3), float32))), 'sensor_data': Dict('base_camera': Dict('rgb': Box(0, 255, (1, 128, 128, 3), uint8), 'depth': Box(-32768, 32767, (1, 128, 128, 1), int16))))
env = FlattenRGBDObservationWrapper(env)
print(env.observation_space)
# Dict('state': Box(-inf, inf, (1, 29), float32), 'rgb': Box(-32768, 32767, (1, 128, 128, 3), int16), 'depth': Box(-32768, 32767, (1, 128, 128, 1), int16))
```

----------------------------------------

TITLE: Indexing and Slicing Pose Objects Python
DESCRIPTION: Illustrates how to use standard Python/NumPy/PyTorch-like slicing, indexing (integer, slice, boolean mask), and the `.shape` attribute to access subsets or properties of batched `Pose` objects.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_8

LANGUAGE: python
CODE:
```
# assume pose object here if of shape (4, 7) managing 4 different poses
pose.shape 
# returns (4, 7)
pose[2]
# returns a single Pose object with shape (1, 7) managing 1 pose
pose[0:2]
# returns a single Pose object managing the poses at indexes 0 to 2
pose[[True, False, False, True]]
# returns a single Pose object managing poses at indexes 0 and 3
```

----------------------------------------

TITLE: Importing Libraries for PyTorch Dataset (Python)
DESCRIPTION: This snippet shows the initial import statements for a PyTorch `Dataset` implementation designed to load ManiSkill trajectory data from HDF5 files. It imports necessary libraries like `h5py` for handling HDF5, `numpy` for numerical operations, `torch.utils.data.Dataset` as the base class, `tqdm` for progress bars, and ManiSkill utility functions for I/O, Sapien interaction, and general utilities. These imports are prerequisites for building a custom dataset loader.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_4

LANGUAGE: python
CODE:
```
from typing import Union
import h5py
import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from mani_skill.utils.io_utils import load_json
from mani_skill.utils import sapien_utils
from mani_skill.utils import common
```

----------------------------------------

TITLE: Disabling ManiSkill Asset Download Prompt
DESCRIPTION: This Bash command sets the 'MS_SKIP_ASSET_DOWNLOAD_PROMPT' environment variable to '1'. This prevents ManiSkill from displaying interactive prompts when required assets are not found, useful for automated scripts or environments where interaction is not possible.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_4

LANGUAGE: Bash
CODE:
```
export MS_SKIP_ASSET_DOWNLOAD_PROMPT=1
```

----------------------------------------

TITLE: Importing PD Joint Position Controller Config - Python
DESCRIPTION: Imports the `PDJointPosControllerConfig` class from the ManiSkill library. This class is used to configure the PD Joint Position controller, which controls specific joint positions using a PD (Proportional-Derivative) control loop based on input actions.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/controllers.md#_snippet_1

LANGUAGE: python
CODE:
```
from mani_skill.agents.controllers import PDJointPosControllerConfig
```

----------------------------------------

TITLE: Training State-based Behavior Cloning (shell)
DESCRIPTION: This command-line snippet executes the `bc.py` script to train a state-based Behavior Cloning policy on the 'PushCube-v1' environment. It specifies the path to the demonstration data, the 'pd_ee_delta_pos' control mode, the 'cpu' simulation backend, a maximum of 100 steps per episode, and a total of 10000 training iterations.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/bc/README.md#_snippet_1

LANGUAGE: shell
CODE:
```
python bc.py --env-id "PushCube-v1" \
  --demo-path ~/.maniskill/demos/PushCube-v1/motionplanning/trajectory.state.pd_ee_delta_pos.cpu.h5 \
  --control-mode "pd_ee_delta_pos" --sim-backend "cpu" --max-episode-steps 100 \
  --total-iters 10000
```

----------------------------------------

TITLE: Replaying Trajectory Across Simulation Backends in ManiSkill Bash
DESCRIPTION: Illustrates replaying a trajectory to generate a new trajectory suitable for a different simulation backend (specifically forcing the 'physx_cuda' GPU backend). It uses the initial environment state (`--use-first-env-state`) and sets specific control (`pd_joint_delta_pos`) and observation (`state`) modes. This is useful for converting CPU-collected demos for GPU training. Requires a trajectory file and the specified simulation backend installed.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/replay.md#_snippet_4

LANGUAGE: bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path path/to/trajectory.h5 \
  --use-first-env-state -b "physx_cuda" \
  -c pd_joint_delta_pos -o state \
  --save-traj
```

----------------------------------------

TITLE: Run GPU Simulation with Sensor Video Recording (Bash)
DESCRIPTION: Executes the GPU simulation benchmark for the `PickCube-v1` task with 64 environments. It saves a video recording of the visual observations obtained from the agent's sensors, such as RGB and depth images, allowing visualization of the agent's perspective.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_9

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.benchmarking.gpu_sim -e "PickCube-v1" -n 64 \
  --save-video --render-mode="sensors"
```

----------------------------------------

TITLE: Benchmark GPU Simulation on PickCube (Bash)
DESCRIPTION: Runs a performance benchmark for the GPU simulation feature using the `PickCube-v1` task. It simulates 4096 parallel environments (`-n 4096`) to demonstrate the high throughput achievable with GPU acceleration.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_8

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.benchmarking.gpu_sim -e "PickCube-v1" -n 4096
```

----------------------------------------

TITLE: Run ManiSkill Benchmarks via GPU Simulation Script Bash
DESCRIPTION: Provides example bash commands to execute the 'gpu_sim.py' script for running performance benchmarks on ManiSkill environments. Examples cover different environments ('CartpoleBalanceBenchmark-v1', 'FrankaMoveBenchmark-v1', 'FrankaPickCubeBenchmark-v1'), number of environments (-n), observation modes (-o=state or -o=rgb), and optional camera settings (--num-cams, --cam-width, --cam-height) or simulation frequencies (--sim-freq, --control-freq).
SOURCE: https://github.com/haosulab/maniskill/blob/main/mani_skill/examples/benchmarking/README.md#_snippet_2

LANGUAGE: Bash
CODE:
```
python gpu_sim.py -e "CartpoleBalanceBenchmark-v1" \
    -n=2048 -o=state

python gpu_sim.py -e "CartpoleBalanceBenchmark-v1" \
    -n=1024 -o=rgb --num-cams=1 --cam-width=256 --cam-height=256

python gpu_sim.py -e "FrankaMoveBenchmark-v1" \
    -n=2048 -o=state --sim-freq=100 --control-freq=50

python gpu_sim.py -e "FrankaPickCubeBenchmark-v1" \
    -n=2048 -o=state --sim-freq=100 --control-freq=50
```

----------------------------------------

TITLE: Downloading ManiSkill Demonstrations - Bash
DESCRIPTION: This Python command executed via bash downloads demonstration trajectories for a specified ManiSkill task, such as "PickCube-v1". The downloaded data is used as prior data for the RLPD training process.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_3

LANGUAGE: bash
CODE:
```
python -m mani_skill.utils.download_demo "PickCube-v1"
```

----------------------------------------

TITLE: Setting up Behavior Cloning Environment (shell)
DESCRIPTION: This snippet provides shell commands to create a new conda environment named 'behavior-cloning-ms' with Python 3.9, activate the environment, and install the current project directory in editable mode using pip. This prepares the necessary environment and dependencies for running the Behavior Cloning code.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/bc/README.md#_snippet_0

LANGUAGE: shell
CODE:
```
conda create -n behavior-cloning-ms python=3.9
conda activate behavior-cloning-ms
pip install -e .
```

----------------------------------------

TITLE: Installing ManiSkill and Torch Bash
DESCRIPTION: This snippet installs the ManiSkill simulation environment and a specific version of the PyTorch deep learning framework using pip. These are required for running the simulation and parts of the overall system. Ensure the environment from the previous step is active.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rfcl/README.md#_snippet_1

LANGUAGE: bash
CODE:
```
pip install mani_skill
pip install torch==2.3.1
```

----------------------------------------

TITLE: Installing Diffusion Policy Dependencies (Bash)
DESCRIPTION: This snippet provides the necessary commands to create a dedicated Conda or Mamba environment for Diffusion Policy within ManiSkill, activate the newly created environment, and install the project dependencies directly from the local source code in editable mode using pip.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/diffusion_policy/README.md#_snippet_0

LANGUAGE: Bash
CODE:
```
conda create -n diffusion-policy-ms python=3.9\nconda activate diffusion-policy-ms\npip install -e .
```

----------------------------------------

TITLE: Installing ACT Dependencies with Conda/Pip Bash
DESCRIPTION: This snippet provides the bash commands to set up a Python environment using conda, activate it, and install the project dependencies (likely from the local directory in editable mode) using pip. It requires conda/mamba to be installed on the system. The commands create a new environment, activate it, and then install the necessary Python packages.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/act/README.md#_snippet_0

LANGUAGE: bash
CODE:
```
conda create -n act-ms python=3.9
conda activate act-ms
pip install -e .
```

----------------------------------------

TITLE: Specifying Robots and Loading Agent Pose in ManiSkill (Python)
DESCRIPTION: This code demonstrates how to define which robots are supported in a ManiSkill task using the `SUPPORTED_ROBOTS` class attribute and type hinting for the `agent` attribute. It shows overriding the `_load_agent` method to set the initial pose of the robot using `sapien.Pose`, which is crucial for avoiding initial collisions. The `__init__` method handles robot selection based on `robot_uids` arguments passed during environment creation.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_1

LANGUAGE: python
CODE:
```
from mani_skill.agents.robots import Fetch, Panda

class PushCubeEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda", "fetch"]

    agent: Union[Panda, Fetch]

    def __init__(self, *args, robot_uids="panda", **kwargs):
        # robot_uids="fetch" is possible, or even multi-robot 
        # setups via robot_uids=("fetch", "panda")
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0, 0, 1]))
```

----------------------------------------

TITLE: Creating Environment with Custom Robot - ManiSkill Python
DESCRIPTION: Demonstrates how to instantiate a ManiSkill environment using `gym.make`, specifying the custom robot to be used via its registered string UID (`robot_uids="my_panda"`). This allows loading and interacting with the newly defined robot within a simulation context. Requires importing the custom robot module and `mani_skill.envs`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_1

LANGUAGE: python
CODE:
```
import mani_skill.envs
import my_panda
env = gym.make("EmptyEnv-v1", robot_uids="my_panda")
```

----------------------------------------

TITLE: Replaying ManiSkill Trajectories via Bash
DESCRIPTION: Demonstrates how to use the `replay_trajectory.py` script from the command line. It requires a trajectory `.h5` file and a corresponding `.json` file in the same directory. Options include visualizing the replay or saving it as a video.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/replay.md#_snippet_0

LANGUAGE: bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory --traj-path demos/rigid_body/PickCube-v1/trajectory.h5 --vis
```

LANGUAGE: bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory --traj-path demos/rigid_body/PickCube-v1/trajectory.h5 --save-video
```

LANGUAGE: bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory -h
```

----------------------------------------

TITLE: Run Random Actions Demo with GUI (Bash)
DESCRIPTION: Launches the random action demo for the `ReplicaCAD_SceneManipulation-v1` environment with a graphical user interface enabled (`--render-mode="human"`). This allows for interactive viewing of the simulation as random actions are performed.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_3

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.demo_random_action -e "ReplicaCAD_SceneManipulation-v1" \
  --render-mode="human" # run with GUI
```

----------------------------------------

TITLE: Customizing Simulation Configuration - ManiSkill - Python
DESCRIPTION: Demonstrates how to override the _default_sim_config property in a custom task class (MyCustomTask) to provide a SimConfig object with modified parameters. This allows tasks to tune settings like GPU memory capacity based on task-specific requirements or runtime variables like the number of environments (self.num_envs). Requires importing necessary config dataclasses.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_10

LANGUAGE: python
CODE:
```
from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig
class MyCustomTask(BaseEnv):
    # ...
    @property
    def _default_sim_config(self):
        return SimConfig(
            gpu_memory_config=GPUMemoryConfig(
                max_rigid_contact_count=self.num_envs * max(1024, self.num_envs) * 8,
                max_rigid_patch_count=self.num_envs * max(1024, self.num_envs) * 2,
                found_lost_pairs_capacity=2**26,
            )
        )
```

----------------------------------------

TITLE: Testing ManiSkill Installation with Demo Script
DESCRIPTION: This command executes a built-in example script from ManiSkill to run a brief episode of a rigid-body task ('PickCube-v1') using random actions. It serves as a basic test to verify the installation is working correctly.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_2

LANGUAGE: Bash
CODE:
```
python -m mani_skill.examples.demo_random_action
```

----------------------------------------

TITLE: Run GPU Simulation on OpenCabinetDrawer with Sensor Video (Bash)
DESCRIPTION: Showcases the GPU simulation's ability to run tasks with varying objects and articulations in parallel environments using the `OpenCabinetDrawer-v1` task. It simulates 64 environments and records video of the sensor views.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_11

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.benchmarking.gpu_sim -e "OpenCabinetDrawer-v1" -n 64 \
  --save-video --render-mode="sensors"
```

----------------------------------------

TITLE: Downloading Required ManiSkill Assets (Python Command)
DESCRIPTION: Provides the command-line instruction to download assets necessary for a specific ManiSkill environment ID (`${ENV_ID}`). This utility helps prepare assets if they are not included with the standard package, using the `python -m` syntax to run a ManiSkill module.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_7

LANGUAGE: python
CODE:
```
python -m mani_skill.utils.download_asset ${ENV_ID}
```

----------------------------------------

TITLE: Installing ManiSkill and PyTorch - Bash
DESCRIPTION: This command installs the ManiSkill reinforcement learning environment library and a specific version of PyTorch using pip. It's noted that specific versions are recommended for compatibility with the JAX setup.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_2

LANGUAGE: bash
CODE:
```
pip install mani_skill torch==2.3.1
```

----------------------------------------

TITLE: Merging Articulations for Batched Access in ManiSkill
DESCRIPTION: Shows how to merge a list of `Articulation` objects into a single merged `Articulation` using `Articulation.merge`. This provides batched access to base link properties and padded joint data (`qpos`, `qvel`, `qlimits`) across different articulations, despite potentially varying structures.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_4

LANGUAGE: python
CODE:
```
from mani_skill.utils.structs import Articulation
class MyCustomTask(BaseEnv):
    # ...
    def _load_scene(self, options: dict):
        # ... code to create list of articulations using scene masking
        art = Articulation.merge(articulations, name="name")
        art.pose.p # shape (N, 3)
        art.pose.q # shape (N, 4)
        art.qpos # shape (N, art.max_dof)
        art.qvel # shape (N, art.max_dof)
        art.qlimits # shape (N, art.max_dof, 2)
```

----------------------------------------

TITLE: Training ACT Policy on ManiSkill Task Bash
DESCRIPTION: This bash command demonstrates how to train an ACT policy for the PickCube-v1 task in ManiSkill using a specified number of demonstrations. It sets various training parameters including the environment ID, path to the demonstration data, control mode, simulation backend, number of demos, max episode steps, total iterations, logging and evaluation frequencies, experiment name, and enables tracking with wandb. It requires the ManiSkill environment, demonstration data, and the training script (`train.py`) to be set up.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/act/README.md#_snippet_1

LANGUAGE: bash
CODE:
```
seed=1
demos=100
python train.py --env-id PickCube-v1 \
  --demo-path ~/.maniskill/demos/PickCube-v1/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5 \
  --control-mode "pd_ee_delta_pos" --sim-backend "physx_cpu" --num_demos $demos --max_episode_steps 100 \
  --total_iters 30000 --log_freq 100 --eval_freq 5000 \
  --exp-name=act-PickCube-v1-state-${demos}_motionplanning_demos-$seed \
  --track # track training on wandb
```

----------------------------------------

TITLE: Configuring ManiSkill Asset Directory
DESCRIPTION: This Bash command sets the 'MS_ASSET_DIR' environment variable. ManiSkill uses this variable to determine the directory where it should download and store assets, datasets, and other necessary files, overriding the default location (~/.maniskill/data).
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_3

LANGUAGE: Bash
CODE:
```
export MS_ASSET_DIR=path/to/where/to/save/all/mani_skill_data
```

----------------------------------------

TITLE: Downloading ManiSkill Demonstrations (Bash)
DESCRIPTION: This snippet provides examples of how to use the `python -m mani_skill.utils.download_demo` command-line tool to download demonstration datasets for ManiSkill tasks. It shows how to download data for a specific environment ID (`${ENV_ID}`), list all available datasets (no args), or download all datasets (`all`). Requires a Python environment with ManiSkill installed.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/demos.md#_snippet_0

LANGUAGE: bash
CODE:
```
# Download the demonstration dataset for certain task
python -m mani_skill.utils.download_demo ${ENV_ID}
python -m mani_skill.utils.download_demo # with no args this prints all available datasets
# Download the full datasets (can be very slow)
python -m mani_skill.utils.download_demo all
```

----------------------------------------

TITLE: Defining Robot Controllers Python ManiSkill
DESCRIPTION: Demonstrates how to define a robot's controllers using the `_controller_configs` property within a class inheriting from `BaseAgent`. It configures PD position controllers for arm joints (both absolute and delta) and a PD mimic controller for gripper joints, grouping them into different control modes within a dictionary.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_9

LANGUAGE: python
CODE:
```
class MyPanda(BaseAgent):
    # ...
    arm_joint_names = [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ]
    gripper_joint_names = [
        "panda_finger_joint1",
        "panda_finger_joint2",
    ]

    arm_stiffness = 1e3
    arm_damping = 1e2
    arm_force_limit = 100

    gripper_stiffness = 1e3
    gripper_damping = 1e2
    gripper_force_limit = 100

    @property
    def _controller_configs(self):
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1,
            upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            use_delta=True,
        )
        gripper_pd_joint_pos = PDJointPosMimicControllerConfig(
            self.gripper_joint_names,
            lower=-0.01,  # a trick to have force when the object is thin
            upper=0.04,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
        )

        controller_configs = dict(
            pd_joint_delta_pos=dict(
                arm=arm_pd_joint_delta_pos, gripper=gripper_pd_joint_pos
            ),
            pd_joint_pos=dict(
              arm=arm_pd_joint_pos, gripper=gripper_pd_joint_pos
            ),
        )
        # Make a deepcopy in case users modify any config
        return deepcopy_dict(controller_configs)
```

----------------------------------------

TITLE: Wrapping Environment for NumPy Output (Python)
DESCRIPTION: This Python snippet demonstrates how to use the `CPUGymWrapper` to make a ManiSkill environment return observations, rewards, and other data as unbatched NumPy arrays instead of the default batched Torch tensors. This wrapper is applied after creating the environment with `gym.make` and ensures the environment strictly follows the standard Gymnasium `Env` interface for single environments (when `num_envs=1`).
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/quickstart.md#_snippet_2

LANGUAGE: python
CODE:
```
from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper
env = gym.make(env_id, num_envs=1)
env = CPUGymWrapper(env) # this also completely implements standard Gymnasium Env interface
obs, _ = env.reset() # obs is numpy and unbatched
```

----------------------------------------

TITLE: Wrapping ManiSkill for Single Gym API Python
DESCRIPTION: Shows how to convert a batched ManiSkill environment (specifically when `num_envs=1`) into a standard, single-instance gymnasium environment using the `CPUGymWrapper`. This wrapper unbatches the tensors and converts them to NumPy arrays, making the API compatible with algorithms expecting a standard single `gym.Env`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/reinforcement_learning/setup.md#_snippet_1

LANGUAGE: python
CODE:
```
import mani_skill.envs
import gymnasium as gym
from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper
N = 1
env = gym.make("PickCube-v1", num_envs=N)
env = CPUGymWrapper(env)
env.action_space # shape (D, )
env.observation_space # shape (...)
env.reset()
obs, rew, terminated, truncated, info = env.step(env.action_space.sample())
# obs (...), rew (float), terminated (bool), truncated (bool)
```

----------------------------------------

TITLE: Getting Object Bounding Box - ManiSkill - Python
DESCRIPTION: Shows how to iterate through a list of loaded objects (_objs) in the _after_reconfigure method, retrieve their combined collision mesh using get_first_collision_mesh, access the bounding box (bounding_box.bounds), and extract information like the minimum Z coordinate for placement. This method is only available after simulation reconfiguration. Requires trimesh dependency.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_8

LANGUAGE: python
CODE:
```
def _after_reconfigure(self, options: dict):
    self.object_zs = []
    # self._objs is a list of Actor objects
    for obj in self._objs:
        collision_mesh = obj.get_first_collision_mesh()
        # this value is used to set object pose so the bottom is at z=0
        self.object_zs.append(-collision_mesh.bounding_box.bounds[0, 2])
    self.object_zs = common.to_tensor(self.object_zs)
```

----------------------------------------

TITLE: Configuring Robot Root Link - ManiSkill Python
DESCRIPTION: Illustrates using the `fix_root_link` attribute within the robot class definition. Setting this to `False` prevents the base link of the robot from being fixed in space, which is necessary for mobile robots like quadrupeds or mobile manipulators to move freely in the environment. Defaults to `True` for most robots.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_3

LANGUAGE: python
CODE:
```
class ANYmalC(BaseAgent):
    # ...
    fix_root_link = False
```

----------------------------------------

TITLE: Setting Environment Reconfiguration Frequency ManiSkill Python
DESCRIPTION: Shows how to include the `reconfiguration_freq` parameter in the environment's `__init__` method. This parameter controls how often the underlying scene geometry is rebuilt during environment resets, affecting performance and randomization, particularly in parallel simulations.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_7

LANGUAGE: python
CODE:
```
class PickSingleYCBEnv(BaseEnv):

    SUPPORTED_ROBOTS = ["panda", "fetch"]
    agent: Union[Panda, Fetch]
    goal_thresh = 0.025

    def __init__(
        self, *args, robot_uids="panda", robot_init_qpos_noise=0.02,
        num_envs=1,
        reconfiguration_freq=None,
        **kwargs,
    ):
        # ...
        if reconfiguration_freq is None:
            if num_envs == 1:
                reconfiguration_freq = 1
            else:
                reconfiguration_freq = 0
        super().__init__(
            *args,
            robot_uids=robot_uids,
            reconfiguration_freq=reconfiguration_freq,
            num_envs=num_envs,
            **kwargs,
        )
```

----------------------------------------

TITLE: Processing ManiSkill Demonstrations for Training Bash
DESCRIPTION: This script processes downloaded demonstration trajectories. It takes the raw trajectory HDF5 file, extracts state information ('-o state') using specific control commands ('-c pd_joint_delta_pos'), uses the first environment state, and saves a processed trajectory file. It is configured to process only the first 5 trajectories.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rfcl/README.md#_snippet_3

LANGUAGE: bash
CODE:
```
env_id="PickCube-v1"
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path ~/.maniskill/demos/${env_id}/motionplanning/trajectory.h5 \
  --use-first-env-state \
  -c pd_joint_delta_pos -o state \
  --save-traj --count 5
```

----------------------------------------

TITLE: Evaluating State-Based PPO Policy (Bash)
DESCRIPTION: Runs the `ppo.py` script in evaluation mode using the `--evaluate` flag and a provided `--checkpoint` path. It specifies the environment (`PushCube-v1`), the number of evaluation environments (fixed to 1 for certain tasks), and the total evaluation steps.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/ppo/README.md#_snippet_2

LANGUAGE: Bash
CODE:
```
python ppo.py --env_id="PushCube-v1" \
   --evaluate --checkpoint=path/to/model.pt \
   --num_eval_envs=1 --num-eval-steps=1000
```

----------------------------------------

TITLE: Exploring ManiSkill Scene Datasets with Random Actions (Bash)
DESCRIPTION: Demonstrates how to run the `demo_random_action` script with different scene environments and configurations. Examples include running headless, with a GUI and specific seed, and running multiple environments with specified seeds and a different robot agent.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/scenes.md#_snippet_1

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.demo_random_action \
  -e "ReplicaCAD_SceneManipulation-v1" \
  --render-mode="rgb_array" --record-dir="videos" # run headless and save video

python -m mani_skill.examples.demo_random_action \
  -e "ArchitecTHOR_SceneManipulation-v1" --render-mode="human" \
  -s 3 # open a GUI and sample a scene with seed 3

# load 4 envs and sample scenes with seeds 0, 1, 2, 3
# use fetch robot
python -m mani_skill.examples.demo_random_action \
  -e "RoboCasaKitchen-v1" \
  -n 4 -s 0 1 2 3 \
  --render-mode="human" -r "fetch"
```

----------------------------------------

TITLE: Defining Robot Sensors Python ManiSkill
DESCRIPTION: Shows how to add sensors to a robot agent by implementing the `_sensor_configs` property. It demonstrates defining a camera sensor (`CameraConfig`) with specified parameters (UID, pose, resolution, FOV, clipping planes) and mounting it to a specific robot link (`camera_link`). This requires inheriting from a robot class (like `Panda`) or `BaseAgent` and using ManiSkill sensor configuration classes.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_13

LANGUAGE: python
CODE:
```
from mani_skill.sensors.camera import CameraConfig
class MyPanda(Panda):
    # ...
    @property
    def _sensor_configs(self):
        return [
            CameraConfig(
                uid="hand_camera",
                pose=sapien.Pose(p=[0, 0, 0], q=[1, 0, 0, 0]),
                width=128,
                height=128,
                fov=np.pi / 2,
                near=0.01,
                far=100,
                mount=self.robot.links_map["camera_link"],
            )
        ]
```

----------------------------------------

TITLE: Setting up Conda Environment and Installing Dependencies - Bash
DESCRIPTION: These commands create a new conda environment with Python 3.9, activate it, and install the necessary JAX libraries with CUDA support from a specific URL, followed by installing the cloned RLPD JAX code in editable mode.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_1

LANGUAGE: bash
CODE:
```
conda create -n "rlpd_ms3" "python==3.9"
conda activate rlpd_ms3
pip install --upgrade "jax[cuda12_pip]==0.4.28" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install -e rlpd_jax
```

----------------------------------------

TITLE: Testing Custom Robot in Simulator - ManiSkill Bash
DESCRIPTION: Provides a Bash command to execute a test script (`test.py`) that utilizes the ManiSkill demo robot script. The `-r "my_panda"` argument specifies the UID of the custom robot to load and display in the simulation visualizer, allowing users to verify the robot's import and initial state. Requires the custom robot module and the ManiSkill example script.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_7

LANGUAGE: bash
CODE:
```
python test.py -r "my_panda" # the uid of your new robot
```

----------------------------------------

TITLE: Querying Net Contact Forces on Actor/Articulation in ManiSkill
DESCRIPTION: Shows how to retrieve the total contact forces acting on an `Actor` or specific links of an `Articulation` using the `get_net_contact_forces` method. The method works consistently across CPU and GPU simulations, providing forces for each parallel environment.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_1

LANGUAGE: python
CODE:
```
actor.get_net_contact_forces() # shape (N, 3), N is number of environments
articulation.get_net_contact_forces(link_names) # shape (N, len(link_names), 3)
```

----------------------------------------

TITLE: Train State-Based SAC MoE Policy (Bash)
DESCRIPTION: This command trains a state-based SAC MoE agent using the `sac_moe.py` script for the PushT-v1 environment. It sets hyperparameters such as the number of parallel environments, update-to-data ratio (utd), buffer size, total training timesteps, evaluation frequency, and the 'pd_ee_delta_pos' control mode. This is a sample command for initiating a state-based reinforcement learning training run.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/experimental/sac_moe/README.md#_snippet_0

LANGUAGE: Bash
CODE:
```
python sac_moe.py --env_id="PushT-v1" \
  --num_envs=32 --utd=0.5 --buffer_size=500_000 \
  --total_timesteps=1_000_000 --eval_freq=50_000 --control-mode="pd_ee_delta_pos"
```

----------------------------------------

TITLE: Running Default State-Based TD-MPC2 Training (Bash)
DESCRIPTION: This command initiates state-based training of the TD-MPC2 algorithm with default configuration settings. It specifies the environment ID `PushCube-v1` and runs training for 1 million steps with 5 million parameters using 32 parallel environments.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/tdmpc2/README.md#_snippet_1

LANGUAGE: bash
CODE:
```
python train.py env_id=PushCube-v1
```

----------------------------------------

TITLE: Downloading ManiSkill Scene Datasets (Bash)
DESCRIPTION: Provides command-line examples to list available scene datasets and download specific ones like ReplicaCAD, RoboCasa, and AI2THOR using the `mani_skill.utils.download_asset` utility script.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/scenes.md#_snippet_0

LANGUAGE: bash
CODE:
```
# list all scene datasets available for download
python -m mani_skill.utils.download_asset --list "scene"
python -m mani_skill.utils.download_asset ReplicaCAD # small scene and fast to download
python -m mani_skill.utils.download_asset RoboCasa # lots of procedurally generated scenes and fast to download
python -m mani_skill.utils.download_asset AI2THOR # lots of scenes and slow to download
```

----------------------------------------

TITLE: Installing Vulkan Library on Ubuntu
DESCRIPTION: This command uses the apt package manager to install the core Vulkan runtime library ('libvulkan1') on Ubuntu Linux. This library is required for rendering support in ManiSkill.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/installation.md#_snippet_5

LANGUAGE: Bash
CODE:
```
sudo apt-get install libvulkan1
```

----------------------------------------

TITLE: Running SAPIEN Hello World Example (Shell)
DESCRIPTION: This command executes the 'hello_world' example provided with the SAPIEN library. It serves as a basic test to verify that the SAPIEN installation, including its rendering components (using Vulkan), is working correctly, typically indicated by the appearance of a simple GUI window.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/macos_install.md#_snippet_4

LANGUAGE: Shell
CODE:
```
python -m sapien.example.hello_world
```

----------------------------------------

TITLE: Running ManiSkill Simulation Examples in Docker (bash)
DESCRIPTION: These commands demonstrate how to run ManiSkill simulation examples within a Docker container. The first command pulls the necessary image. The subsequent commands run the container with GPU support and shared PID namespace, executing specific Python scripts provided in the `maniskill/base` image. Dependencies: Docker, NVIDIA Container Toolkit, `maniskill/base` image.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/docker.md#_snippet_1

LANGUAGE: bash
CODE:
```
docker pull maniskill/base
docker run --rm -it --gpus all --pid host maniskill/base python -m mani_skill.examples.demo_random_action
docker run --rm -it --gpus all --pid host maniskill/base python -m mani_skill.examples.benchmarking.gpu_sim
```

----------------------------------------

TITLE: Defining Control Step Hooks in ManiSkill Python
DESCRIPTION: This snippet illustrates the structure for implementing `_before_control_step` and `_after_control_step` methods within a custom ManiSkill task class. These methods serve as hooks to execute custom logic immediately before or after an action is applied and the simulation steps, but critically, before observations are computed and returned to the user.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_13

LANGUAGE: python
CODE:
```
class MyCustomTask(BaseEnv):
    # ...
    def _before_control_step(self):
        # override this in your task class to run code before actions have been taken
        pass
    def _after_control_step(self):
        # override this in your task class to run code after actions have been taken
        pass
```

----------------------------------------

TITLE: Train Vision-Based SAC on ManiSkill Tasks (bash)
DESCRIPTION: These commands show how to train vision-based Soft Actor Critic (SAC) agents using RGB or RGB+Depth observations on the 'PickCube-v1' ManiSkill environment. Key parameters include the observation mode (`obs_mode`), camera dimensions (`camera_width`, `camera_height`), number of environments, buffer size, timesteps, evaluation frequency, and control mode. Tuning the buffer size is crucial for vision-based training due to memory usage. Requires the `sac_rgbd.py` script and a ManiSkill environment setup.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/sac/README.md#_snippet_1

LANGUAGE: bash
CODE:
```
python sac_rgbd.py --env_id="PickCube-v1" --obs_mode="rgb" \
  --num_envs=32 --utd=0.5 --buffer_size=300_000 \
  --control-mode="pd_ee_delta_pos" --camera_width=64 --camera_height=64 \
  --total_timesteps=1_000_000 --eval_freq=10_000

python sac_rgbd.py --env_id="PickCube-v1" --obs_mode rgb+depth \
  --num_envs=32 --utd=0.5 --buffer_size=300_000 \
  --control-mode="pd_ee_delta_pos" --camera_width=64 --camera_height=64 \
  --total_timesteps=1_000_000 --eval_freq=10_000 
```

----------------------------------------

TITLE: Train Vision-Based SAC MoE Policy (Bash)
DESCRIPTION: These commands train vision-based SAC MoE agents using the `sac_moe_rgbd.py` script for the PickCube-v1 environment. Examples are provided for using either RGB-only or RGB+Depth observations, specifying parameters like the number of environments, utd, buffer size, control mode, camera resolution (64x64), total timesteps, and evaluation frequency. They demonstrate how to configure and run vision-based training with different observation modalities.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/experimental/sac_moe/README.md#_snippet_1

LANGUAGE: Bash
CODE:
```
python sac_moe_rgbd.py --env_id="PickCube-v1" --obs_mode="rgb" \
  --num_envs=32 --utd=0.5 --buffer_size=500_000 \
  --control-mode="pd_ee_delta_pos" --camera_width=64 --camera_height=64 \
  --total_timesteps=1_000_000 --eval_freq=10_000
```

LANGUAGE: Bash
CODE:
```
python sac_moe_rgbd.py --env_id="PickCube-v1" --obs_mode rgb+depth \
  --num_envs=32 --utd=0.5 --buffer_size=500_000 \
  --control-mode="pd_ee_delta_pos" --camera_width=64 --camera_height=64 \
  --total_timesteps=1_000_000 --eval_freq=10_000
```

----------------------------------------

TITLE: Defining Robot Keyframe - ManiSkill Python
DESCRIPTION: Demonstrates how to add a `keyframes` dictionary attribute to the robot class, allowing the definition of predefined robot poses or states. This example defines a 'rest' keyframe specifying a target joint position configuration (`qpos`) and a base pose. Keyframes are useful for initializing the robot to specific states. Requires `Keyframe` and `numpy`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_5

LANGUAGE: python
CODE:
```
class MyPanda(BaseAgent):
    # ...
    keyframes = dict(
        rest=Keyframe(
            qpos=np.array(
                [0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, np.pi / 4, 0.04, 0.04]
            ),
            pose=sapien.Pose(),
        )
    )
```

----------------------------------------

TITLE: Benchmarking GPU Simulation Performance - Bash
DESCRIPTION: Executes a command-line script to benchmark the GPU simulation performance and memory usage for a specific registered environment ID. It tests running a large number of parallel environments with state observations.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/contributing/tasks.md#_snippet_5

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.benchmarking.gpu_sim -e "YourEnv-v1" -n=4096 -o=state
```

----------------------------------------

TITLE: Running Visual-Based TD-MPC2 Training (Bash)
DESCRIPTION: Launch visual (RGB) based TD-MPC2 training with specific parameters tailored for visual observations. This command sets the buffer size, steps, seed, experiment name, environment ID, type (GPU), number of environments, control mode, observation type (rgb), video saving, and Weights & Biases logging, requiring sufficient CPU memory.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/tdmpc2/README.md#_snippet_3

LANGUAGE: bash
CODE:
```
python train.py buffer_size=500_000 steps=5_000_000 seed=1 exp_name=default \
  env_id=PushCube-v1 env_type=gpu num_envs=32 control_mode=pd_ee_delta_pose obs=rgb \
  save_video_local=false wandb=true wandb_entity=??? wandb_project=??? wandb_group=??? wandb_name=??? setting_tag=???
```

----------------------------------------

TITLE: Running ManiSkill Random Action Demo (Shell)
DESCRIPTION: This command runs a random action demonstration for the 'PushT-v1' environment within ManiSkill, enabling the 'human' render mode to display the simulation graphically. This is the final test to confirm that ManiSkill, SAPIEN, and Vulkan are all correctly installed and integrated.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/macos_install.md#_snippet_5

LANGUAGE: Shell
CODE:
```
python -m mani_skill.examples.demo_random_action -e PushT-v1 --render-mode="human"
```

----------------------------------------

TITLE: Running ManiSkill GUI Headless with VNC in Docker (bash)
DESCRIPTION: This command sets up a VNC server within the Docker container for running ManiSkill GUI applications on a headless server. It installs necessary packages, starts a virtual frame buffer, and launches the VNC server, exposing port 5900. The port needs to be forwarded to access it from a VNC viewer on the client machine. Dependencies: Docker, `haosulab/mani-skill` image, a VNC client on the accessing machine.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/docker.md#_snippet_3

LANGUAGE: bash
CODE:
```
# https://www.richud.com/wiki/Ubuntu_Fluxbox_GUI_with_x11vnc_and_Xvfb
docker run --rm --gpus all -p 5900:5900 \
    haosulab/mani-skill \
    apt update && bash -c "apt install -yqq x11vnc fluxbox && x11vnc -create -env FD_PROG=/usr/bin/fluxbox  -env X11VNC_FINDDISPLAY_ALWAYS_FAILS=1 -env X11VNC_CREATE_GEOM=${1:-1920x1080x16} -gone 'pkill Xvfb' -nopw"
```

----------------------------------------

TITLE: Running Advanced State-Based TD-MPC2 Training (Bash)
DESCRIPTION: Execute state-based TD-MPC2 training with custom parameters using this command. It allows configuring model size, number of steps, random seed, experiment name, environment type (GPU), number of environments, control mode, observation type (state), video saving, and Weights & Biases logging settings.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/tdmpc2/README.md#_snippet_2

LANGUAGE: bash
CODE:
```
python train.py model_size=5 steps=1_000_000 seed=1 exp_name=default \
  env_id=PushCube-v1 env_type=gpu num_envs=32 control_mode=pd_ee_delta_pose obs=state \
  save_video_local=false wandb=true wandb_entity=??? wandb_project=??? wandb_group=??? wandb_name=??? setting_tag=???
```

----------------------------------------

TITLE: Replaying Trajectory Control Mode in ManiSkill Bash
DESCRIPTION: Demonstrates how to replay a saved trajectory from a source control mode (implicitly inferred from the trajectory file) to a target control mode (`pd_ee_delta_pose`) using the ManiSkill replay tool. It saves the replayed trajectory with state observations. Requires a valid trajectory file (`--traj-path`).
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/replay.md#_snippet_2

LANGUAGE: bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path path/to/trajectory.h5 \
  -c pd_ee_delta_pose -o state \
  --save-traj
```

----------------------------------------

TITLE: Training RLPD Model (Sample Efficient) - Bash
DESCRIPTION: This bash script trains the RLPD model using a sample-efficient configuration. It requires fewer environment samples to solve the task but runs slower, demonstrating the trade-off between sample efficiency and wall-clock training time.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_6

LANGUAGE: bash
CODE:
```
env_id=PickCube-v1
demos=1000 # number of demos to train on.
seed=42
XLA_PYTHON_CLIENT_PREALLOCATE=false python train_ms3.py configs/base_rlpd_ms3_sample_efficient.yml \
  logger.exp_name="rlpd-${env_id}-state-${demos}_rl_demos-${seed}-sample_efficient" logger.wandb=True \
  seed=${seed} train.num_demos=${demos} train.steps=100_000 \
  env.env_id=${env_id} \
  train.dataset_path="~/.maniskill/demos/${env_id}/rl/trajectory.state.pd_joint_delta_pos.cpu.h5"
```

----------------------------------------

TITLE: Loading URDF and Inspecting Joints - ManiSkill Python
DESCRIPTION: Provides example Python code for directly loading a URDF file using `URDFLoader` and printing the keys of the `active_joints_map`. This is a debugging technique to inspect which joints ManiSkill recognizes as active (non-fixed) in the loaded articulation, which is crucial for defining controllers. Requires `sapien`, `ManiSkillScene`, and `URDFLoader`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_4

LANGUAGE: python
CODE:
```
import sapien
from mani_skill.envs.scene import ManiSkillScene
from mani_skill.utils.building import URDFLoader
loader = URDFLoader()
loader.set_scene(ManiSkillScene())
robot = loader.load("path/to/robot.urdf")
print(robot.active_joints_map.keys())
```

----------------------------------------

TITLE: Importing Actor Building Utilities in ManiSkill (Python)
DESCRIPTION: This simple import statement provides access to predefined utility functions within ManiSkill for building more complex actor shapes, supplementing the basic shapes available through the actor builder itself. It is typically used within the `_load_scene` method to simplify the creation of standard objects.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_3

LANGUAGE: python
CODE:
```
from mani_skill.utils.building import actors
```

----------------------------------------

TITLE: Adding Rewards and Observations to Trajectory in ManiSkill Bash
DESCRIPTION: Shows how to enrich an existing trajectory file by replaying it and adding specific data like rewards (`--record-rewards`, `--reward-mode="normalized_dense"`) and RGB observations (`-o rgb`). The `--use-env-states` flag ensures the environment state is used for replay. Requires a trajectory file and an environment supporting the specified reward and observation modes.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/replay.md#_snippet_3

LANGUAGE: bash
CODE:
```
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path path/to/trajectory.h5 \
  --record-rewards --reward-mode="normalized_dense" -o rgb \
  --use-env-states \
  --save-traj
```

----------------------------------------

TITLE: Training RGBD-based Behavior Cloning (shell)
DESCRIPTION: This commented-out command-line snippet illustrates how to run the `bc_rgbd.py` script for training a Behavior Cloning policy using RGBD observations on 'PushCube-v1'. Similar to the state-based command, it defines the environment, demo path, control mode, backend, max episode steps, and total iterations, targeting the RGBD-specific training script.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/bc/README.md#_snippet_2

LANGUAGE: shell
CODE:
```
python bc_rgbd.py --env-id "PushCube-v1" \
  --demo-path ~/.maniskill/demos/PushCube-v1/motionplanning/trajectory.state.pd_ee_delta_pos.cpu.h5 \
  --control-mode "pd_ee_delta_pos" --sim-backend "cpu" --max-episode-steps 100 \
  --total-iters 10000
```

----------------------------------------

TITLE: Overriding Specific Sensor Camera Configuration in ManiSkill Env (Python)
DESCRIPTION: This snippet shows how to use `gym.make` to override the configuration of a specific camera within a category, identified by its name (e.g., `camera_0`). The override configuration is provided within a dictionary keyed by the camera's name under the relevant category configuration.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/sensors.md#_snippet_1

LANGUAGE: python
CODE:
```
gym.make("PickCube-v1",
  sensor_configs=dict(camera_0=dict(width=320, height=240)),
)
```

----------------------------------------

TITLE: Evaluating Visual (RGB) PPO Policy (Bash)
DESCRIPTION: Runs the `ppo_rgb.py` script in evaluation mode using the `--evaluate` flag and a provided `--checkpoint` path. It specifies the environment (`PickCube-v1`), the number of evaluation environments (fixed to 1), and the total evaluation steps, saving videos to a specified output directory.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/ppo/README.md#_snippet_4

LANGUAGE: Bash
CODE:
```
python ppo_rgb.py --env_id="PickCube-v1" \
  --evaluate --checkpoint=path/to/model.pt \
  --num_eval_envs=1 --num-eval-steps=1000
```

----------------------------------------

TITLE: Replaying ManiSkill Trajectory with pd_joint_delta_pos Control Mode (Shell)
DESCRIPTION: This shell command executes the `replay_trajectory` Python module script provided by ManiSkill. It replays a specified `.h5` trajectory file, converts the actions to the `pd_joint_delta_pos` control mode, saves the replayed trajectory to a new file, disables observation recording during replay, and uses 10 parallel processes for faster execution. Requires a ManiSkill installation and a valid trajectory file.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/datasets/replay.md#_snippet_1

LANGUAGE: shell
CODE:
```
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path demos/rigid_body/PickCube-v1/trajectory.h5 \
  --save-traj --target-control-mode pd_joint_delta_pos \
  --obs-mode none --num-procs 10

```

----------------------------------------

TITLE: Training RFCL Model (Sample Efficient) Bash
DESCRIPTION: This command trains the RFCL model using a sample-efficient configuration. Similar to the wall-time efficient version, it sets parameters for the environment, demos (5), seed, steps (1M), and dataset path, but uses the 'configs/base_sac_ms3_sample_efficient.yml' configuration file.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rfcl/README.md#_snippet_5

LANGUAGE: bash
CODE:
```
env_id=PickCube-v1
demos=5 # number of demos to train on
seed=42
XLA_PYTHON_CLIENT_PREALLOCATE=false python train.py configs/base_sac_ms3_sample_efficient.yml \
  logger.exp_name=rfcl-${env_id}-state-${demos}_motionplanning_demos-${seed}-sample_efficient logger.wandb=True \
  seed=${seed} train.num_demos=${demos} train.steps=1_000_000 \
  env.env_id=${env_id} \
  train.dataset_path="~/.maniskill/demos/${env_id}/motionplanning/trajectory.state.pd_joint_delta_pos.cpu.h5"
```

----------------------------------------

TITLE: Including Custom State Variables in ManiSkill Tasks
DESCRIPTION: Shows how to add custom state variables to the environment's state dictionary for improved reproducibility. This involves overriding the `get_state_dict` and `set_state_dict` methods in a custom task class to include and restore task-specific data.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_6

LANGUAGE: python
CODE:
```
class MyCustomTask(BaseEnv):
    # ...
    def get_state_dict(self):
        state_dict = super().get_state_dict()
        state_dict["height"] = self.height
        return state_dict
    def set_state_dict(self, state_dict):
        super().set_state_dict(state_dict)
        self.height = state_dict["height"]
```

----------------------------------------

TITLE: Download ReplicaCAD Asset (Bash)
DESCRIPTION: Downloads the necessary dataset assets for ReplicaCAD, which are required to run tasks set in realistic indoor scenes like `ReplicaCAD_SceneManipulation-v1`. This is a prerequisite step before running demos using these assets.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_1

LANGUAGE: bash
CODE:
```
python -m mani_skill.utils.download_asset "ReplicaCAD"
```

----------------------------------------

TITLE: Getting Segmentation ID Map (Python)
DESCRIPTION: Demonstrates how to initialize a ManiSkill environment and access its internal mapping from segmentation IDs to corresponding Sapien entities (Actors or Links). This is useful for understanding which object corresponds to a particular ID in segmentation mask data.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/observation.md#_snippet_1

LANGUAGE: python
CODE:
```
import gymnasium as gym
import mani_skill.envs
from mani_skill.utils.structs import Actor, Link
env = gym.make("PushCube-v1", obs_mode="rgbd")
for obj_id, obj in sorted(env.unwrapped.segmentation_id_map.items()):
    if isinstance(obj, Actor):
        print(f"{obj_id}: Actor, name - {obj.name}")
    elif isinstance(obj, Link):
        print(f"{obj_id}: Link, name - {obj.name}")
```

----------------------------------------

TITLE: Installing Dependencies for Fast PPO (Bash)
DESCRIPTION: Installs the `torchrl` and `tensordict` libraries required to use the experimental fast PPO implementation (`ppo_fast.py`). These libraries are part of the PyTorch ecosystem and are necessary for leveraging features like CUDA Graphs.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/ppo/README.md#_snippet_0

LANGUAGE: Bash
CODE:
```
pip install torchrl tensordict
```

----------------------------------------

TITLE: Adding Vulkan Paths to Environment Variables (Shell)
DESCRIPTION: This snippet updates key environment variables (PATH, VK_ICD_FILENAMES, VK_LAYER_PATH, DYLD_LIBRARY_PATH) to include directories from the Vulkan SDK. This allows the system to find Vulkan executables, ICD files, layers, and libraries, enabling applications that use Vulkan to function correctly.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/macos_install.md#_snippet_3

LANGUAGE: Shell
CODE:
```
export PATH=$VULKAN_SDK/bin:$PATH
export VK_ICD_FILENAMES=$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json
export VK_LAYER_PATH=$VULKAN_SDK/share/vulkan/explicit_layer.d
export DYLD_LIBRARY_PATH=$VULKAN_SDK/lib:$DYLD_LIBRARY_PATH
```

----------------------------------------

TITLE: Training State-Based Diffusion Policy Model (Bash)
DESCRIPTION: This Bash command line demonstrates how to initiate training for a state-based Diffusion Policy model on a specific ManiSkill task (PickCube-v1) using a pre-recorded state-only demonstration file. It configures various training parameters including the number of demonstrations, control mode, simulator backend, maximum episode steps, total iterations, and experiment naming.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/diffusion_policy/README.md#_snippet_1

LANGUAGE: Bash
CODE:
```
seed=1\ndemos=100\npython train.py --env-id PickCube-v1 \\\n  --demo-path ~/.maniskill/demos/PickCube-v1/motionplanning/trajectory.state.pd_ee_delta_pos.physx_cpu.h5 \\\n  --control-mode \"pd_ee_delta_pos\" --sim-backend \"physx_cpu\" --num-demos ${demos} --max_episode_steps 100 \\\n  --total_iters 30000 \\\n  --exp-name diffusion_policy-PickCube-v1-state-${demos}_motionplanning_demos-${seed} \\\n  --track # track training on wandb
```

----------------------------------------

TITLE: Installing RFCL Core Dependencies Bash
DESCRIPTION: This snippet installs the core RFCL dependencies. It creates a new conda environment named 'rfcl' with Python 3.9, activates it, and then installs jax with CUDA support and the RFCL jax package in editable mode using pip. Requires conda/mamba and a CUDA-compatible system for the jax[cuda] installation.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rfcl/README.md#_snippet_0

LANGUAGE: bash
CODE:
```
conda create -n "rfcl" "python==3.9"
conda activate rfcl
pip install "jax[cuda12_pip]==0.4.28" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install -e rfcl_jax
```

----------------------------------------

TITLE: Running ManiSkill GUI Apps in Docker with X11 (bash)
DESCRIPTION: This snippet shows how to run ManiSkill applications with a graphical user interface (GUI) from within a Docker container by allowing the container to access the host's X server. This involves allowing X11 connections from the container and mounting the X11 socket directory and exporting the DISPLAY environment variable to the container. Dependencies: Docker, X11 server on the host, `haosulab/mani-skill` image.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/getting_started/docker.md#_snippet_2

LANGUAGE: bash
CODE:
```
# Allow local X11 connections
xhost +local:root
# Run ManiSkill docker image with the NVIDIA GPU
docker run --rm -it --gpus all \
    -v /tmp/.X11-unix:/tmp/.X11-unix -e DISPLAY \
    haosulab/mani-skill \
    python -m mani_skill.examples.demo_manual_control -e PickCube-v0 --enable-sapien-viewer
```

----------------------------------------

TITLE: Merging Actors for Batched Access in ManiSkill
DESCRIPTION: Demonstrates how to merge a list of individual `Actor` objects into a single merged `Actor` object using `Actor.merge`. This allows for batched access to common properties like pose (`pose.p`, `pose.q`) across all parallel environments, simplifying task code.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_3

LANGUAGE: python
CODE:
```
from mani_skill.utils.structs import Actor
class MyCustomTask(BaseEnv):
    # ...
    def _load_scene(self, options: dict):
        # ... code to create list of actors as shown in last code snippet
        obj = Actor.merge(actors, name="ycb_object")
        obj.pose.p # shape (N, 3)
        obj.pose.q # shape (N, 4)
        # etc.
```

----------------------------------------

TITLE: Installing TD-MPC2 ManiSkill Dependencies using Conda (Bash)
DESCRIPTION: This snippet outlines the recommended method for installing the project dependencies using the Conda package manager. It involves creating a new environment from the provided `environment.yaml` file and then activating the newly created environment.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/tdmpc2/README.md#_snippet_0

LANGUAGE: bash
CODE:
```
conda env create -f environment.yaml
conda activate tdmpc2-ms
```

----------------------------------------

TITLE: Run GPU Simulation on PickSingleYCB with Sensor Video (Bash)
DESCRIPTION: Demonstrates the GPU simulation's capability to handle diverse parallel environments using the `PickSingleYCB-v1` task. It runs 64 environments simultaneously and records a video showcasing the sensor observations from these varied instances.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_10

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.benchmarking.gpu_sim -e "PickSingleYCB-v1" -n 64 \
  --save-video --render-mode="sensors"
```

----------------------------------------

TITLE: Training RGB-Based Diffusion Policy Model (Bash)
DESCRIPTION: This Bash command shows an example of training an RGB-based Diffusion Policy model for a ManiSkill task, specifically using visual (RGB) demonstration data. It sets parameters similar to the state-based training, such as environment ID, demo path, control mode, and iterations, but explicitly specifies 'rgb' as the observation mode for visual input.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/diffusion_policy/README.md#_snippet_2

LANGUAGE: Bash
CODE:
```
seed=1\ndemos=100\npython train_rgbd.py --env-id PickCube-v1 \\\n  --demo-path ~/.maniskill/demos/PickCube-v1/motionplanning/trajectory.rgb.pd_ee_delta_pos.physx_cpu.h5 \\\n  --control-mode \"pd_ee_delta_pos\" --sim-backend \"physx_cpu\" --num-demos ${demos} --max_episode_steps 100 \\\n  --total_iters 30000 --obs-mode \"rgb\" \\\n  --exp-name diffusion_policy-PickCube-v1-rgb-${demos}_motionplanning_demos-${seed} \\\n  --track
```

----------------------------------------

TITLE: Generating Demonstrations with Trained Policy - Bash
DESCRIPTION: This command executes a Python script to collect a specified number of demonstrations using a previously trained RLPD policy. It utilizes CPU vectorization for parallel generation and saves the resulting trajectories.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_7

LANGUAGE: bash
CODE:
```
XLA_PYTHON_CLIENT_PREALLOCATE=false python rlpd_jax/scripts/collect_demos.py exps/path/to/model.jx \
  num_envs=8 num_episodes=1000
```

----------------------------------------

TITLE: Modifying URDF Loader Properties ManiSkill Python
DESCRIPTION: Shows various properties that can be configured on the `URDFLoader` instance *before* parsing the URDF file. These methods allow modification of physical properties (friction, density), geometric properties (scale), link behavior (root fixing, collision mesh loading), applicable to all or specific links.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_5

LANGUAGE: python
CODE:
```
def _load_scene(self, options):
    loader = scene.create_urdf_loader()
    
    # change friction values of all links
    loader.set_material(static_friction, dynamic_friction, restitution)
    # change friction values of specific links
    loader.set_link_material(link_name, static_friction, dynamic_friction, restitution)
    # change patch radius values of specific links
    loader.set_link_min_patch_radius(link_name, min_patch_radius)
    loader.set_link_patch_radius(link_name, patch_radius)
    # set density of all links
    loader.set_density(density)
    # set density of specific links
    loader.set_link_density(link_name, density)
    # fix/unfix root link in place
    loader.fix_root_link = True # or False
    # change the scale of the loaded articulation geometries (visual+collision)
    loader.scale = 1.0 # default is 1.0
    # if collision meshes contain multiple convex meshes
    # you can set this to True to try and load them
    loader.load_multiple_collisions_from_file = True

    articulation_builders = loader.parse(str(urdf_path))["articulation_builders"]
    builder = articulation_builders[0]
    builder.build(name="my_articulation")
```

----------------------------------------

TITLE: Testing Robot Stability Keyframe Actions Bash ManiSkill
DESCRIPTION: Provides bash commands to test the stability of a robot agent by moving its joints to predefined keyframe positions using the `pd_joint_pos` controller. It demonstrates how to run the test script, specify the robot, controller, and the `--keyframe-actions` flag, including the option to use the GPU backend. This requires the `test.py` script and configured keyframes for the robot.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_12

LANGUAGE: bash
CODE:
```
python test.py -r "my_panda" -c "pd_joint_pos" --keyframe-actions
python test.py -r "my_panda" -c "pd_joint_pos" -b "gpu" --keyframe-actions
```

----------------------------------------

TITLE: Declaring Supported Reward Modes - Python
DESCRIPTION: Labels which reward modes (sparse, dense, normalized_dense, none) the task supports. If 'dense' or 'normalized_dense' are not listed, there is no requirement to implement the corresponding compute functions.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/contributing/tasks.md#_snippet_2

LANGUAGE: python
CODE:
```
class YourEnv(BaseEnv):
    SUPPORTED_REWARD_MODES = ["sparse", "none"]

    # note as dense is not labeled above, you do not need to override 
    # the compute_dense_reward or compute_normalized_dense_reward functions
```

----------------------------------------

TITLE: Querying Pairwise Contact Forces with ManiSkill
DESCRIPTION: Demonstrates how to query contact forces between a specific pair of actors or links using the `get_pairwise_contact_forces` method available on the `self.scene` object within a ManiSkill environment. This method returns the contact forces for each parallel environment.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_0

LANGUAGE: python
CODE:
```
self.scene: ManiSkillScene
forces = self.scene.get_pairwise_contact_forces(actor_1, link_2)
# forces is shape (N, 3) where N is the number of environments
```

----------------------------------------

TITLE: Configuring Render Cameras in ManiSkill (Python)
DESCRIPTION: Implements the `_default_human_render_camera_configs` property to register `CameraConfig` objects specifically for human rendering purposes (`render_mode="rgb_array"` or `env.render_rgb_array()`). These cameras are typically higher resolution and used for visualization or video recording, not usually for agent observations. The pose is set using `sapien_utils.look_at`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/intro.md#_snippet_14

LANGUAGE: python
CODE:
```
from mani_skill.sensors.camera import CameraConfig
class PushCubeEnv(BaseEnv):
    # ...
    @property
    def _default_human_render_camera_configs(self):
        # registers a more high-definition (512x512) camera used just for rendering when render_mode="rgb_array" or calling env.render_rgb_array()
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose=pose, width=512, height=512, fov=1, near=0.01, far=100)
```

----------------------------------------

TITLE: Defining Robot Keyframe with Pose - ManiSkill Python
DESCRIPTION: Shows another example of defining a keyframe, this time including a non-identity base `pose` in addition to joint positions (`qpos`). This is particularly useful for mobile robots to define a starting position and orientation, such as lifting the robot slightly off the ground. Requires `sapien.Pose` and `Keyframe`.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_6

LANGUAGE: python
CODE:
```
class ANYmalC(BaseAgent):
    # ...
    keyframes = dict(
        standing=Keyframe(
            # notice how we set the z position to be above 0, so the robot is not intersecting the ground
            pose=sapien.Pose(p=[0, 0, 0.545]),
            qpos=np.array(
                [0.03, -0.03, 0.03, -0.03, 0.4, 0.4, -0.4, -0.4, -0.8, -0.8, 0.8, 0.8]
            ),
        )
    )
```

----------------------------------------

TITLE: Configuring Mounted Camera in ManiSkill Python
DESCRIPTION: This snippet demonstrates how to define a camera configuration that is mounted to an existing actor in a ManiSkill task. The camera's pose is defined relative to the mounted actor (`self.basketball`), allowing it to follow the object as it moves. It uses `sapien_utils.look_at` to calculate the orientation to face the target.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/advanced.md#_snippet_11

LANGUAGE: python
CODE:
```
from mani_skill.utils import sapien_utils
from mani_skill.sensors.camera import CameraConfig
class MyCustomTask(BaseEnv):
    # ...
    @property
    def _default_sensor_configs(self):
        # look towards the center of the basketball from a positon that is offset
        # (0.3, 0.3, 0.5) away from the basketball
        pose = sapien_utils.look_at(eye=[0.3, 0.3, 0.5], target=[0, 0, 0])
        return [
            CameraConfig(
                uid="ball_cam", p=pose.p, q=pose.q, width=128,
                height=128, fov=np.pi / 2, near=0.01,
                far=100, mount=self.basketball
            )]
```

----------------------------------------

TITLE: Processing ManiSkill Trajectories for RLPD - Bash
DESCRIPTION: This command uses the ManiSkill trajectory replay tool to process downloaded demonstrations. It replays trajectories based on environment state, saves state observations, includes failed demos, and specifies observation types and processing parallelization for use in RLPD.
SOURCE: https://github.com/haosulab/maniskill/blob/main/examples/baselines/rlpd/README.md#_snippet_4

LANGUAGE: bash
CODE:
```
env_id="PickCube-v1"
python -m mani_skill.trajectory.replay_trajectory \
  --traj-path ~/.maniskill/demos/${env_id}/rl/trajectory.h5 \
  --use-env-state --allow-failure \
  -c pd_joint_delta_pos -o state \
  --save-traj --num-procs 4
```

----------------------------------------

TITLE: Configuring Fetch Mobile Base Velocity Controller in ManiSkill
DESCRIPTION: Demonstrates how to define a velocity-based controller configuration for the Fetch robot's mobile base using `PDBaseVelControllerConfig`. It sets the joint names, velocity limits, damping, and force limits, integrating it into the overall controller dictionary for the robot agent.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_robots.md#_snippet_15

LANGUAGE: python
CODE:
```
class Fetch(BaseAgent):
    # ...
    @property
    def _controller_configs(self):
        # ... defining other controllers
        base_pd_joint_vel = PDBaseVelControllerConfig(
            self.base_joint_names,
            lower=[-0.5, -0.5, -3.14],
            upper=[0.5, 0.5, 3.14],
            damping=1000,
            force_limit=500,
        )

        controller_configs = dict(
            pd_joint_delta_pos=dict(
                arm=arm_pd_joint_delta_pos,
                gripper=gripper_pd_joint_pos,
                body=body_pd_joint_delta_pos,
                base=base_pd_joint_vel,
            ),
            # ...
        )
        # ...
```

----------------------------------------

TITLE: Creating Actor Builder ManiSkill Python
DESCRIPTION: Shows the initial step for programmatically creating a custom actor: obtaining an `ActorBuilder` instance directly from the simulation scene object. This builder is then used with the SAPIEN API to define the actor's properties.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/tutorials/custom_tasks/loading_objects.md#_snippet_1

LANGUAGE: python
CODE:
```
def _load_scene(self, options):
    builder = self.scene.create_actor_builder()
```

----------------------------------------

TITLE: Run Motion Planning Demo with GUI (Bash)
DESCRIPTION: Runs a pre-computed motion planning solution for the Panda robot arm on the `StackCube-v1` task. The `--vis` flag enables the graphical user interface, allowing the user to visually observe the execution of the motion plan.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/demos/scripts.md#_snippet_14

LANGUAGE: bash
CODE:
```
python -m mani_skill.examples.motionplanning.panda.run -e "StackCube-v1" --vis # opens up the GUI
```

----------------------------------------

TITLE: Importing PD EE Pos Controller Config - Python
DESCRIPTION: Imports the `PDEEPosControllerConfig` class from the ManiSkill library. This class is used to configure the PD EE Pos controller, which controls only the end-effector's position (not rotation) using inverse kinematics and a PD controller on the joints. It supports root and body translation frames.
SOURCE: https://github.com/haosulab/maniskill/blob/main/docs/source/user_guide/concepts/controllers.md#_snippet_4

LANGUAGE: python
CODE:
```
from mani_skill.agents.controllers import PDEEPosControllerConfig
```