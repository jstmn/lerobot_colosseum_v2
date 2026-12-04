"""Build the one-demonstration LIBERO datasets: one LeRobotDataset per task, from that task's demo_0.

demo_0 is re-rendered in lerobot's own LIBERO sim, the env `lerobot-eval --env.type=libero` uses, so the dataset's
images and state are exactly what the policy sees at evaluation. The sim is set to each recorded state in turn rather
than stepped with the recorded actions: open-loop action replay drifts in the current sim and fails some tasks (e.g.
task 51 for demos 0-4), while state replay reproduces the demonstration exactly. Per frame:
  - observation.images.image / image2: agentview / wrist camera, 256x256, rotated 180 degrees (as
    LiberoProcessorStep does at eval)
  - observation.state: eef position (3) + eef axis-angle (3) + gripper qpos (2), as LiberoProcessorStep builds it
  - action: the demonstration's 7-D delta OSC action

Task indices are LIBERO-100 indices: 0-89 are LIBERO-90, 90-99 are LIBERO-10 (task order 0). No-op actions are
dropped, as in the OpenVLA LIBERO regeneration. The script checks that the demo reaches the goal.

Usage:
    MUJOCO_GL=egl uv run python scripts/libero_1shot/build_datasets.py --root ~/libero_1shot_datasets
    MUJOCO_GL=egl uv run python scripts/libero_1shot/build_datasets.py --root ... --tasks 3 7 --push
"""

import argparse
import json
import logging
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
import torch
from libero.libero import benchmark, get_libero_path

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.processor.env_processor import LiberoProcessorStep
from lerobot.sim.integrations.libero import LiberoEnv

TASK_INDICES = list(range(3, 100, 4))  # 3, 7, ..., 99: 25 tasks
HF_USER = "jstm"
FPS = 20  # LIBERO demos are recorded at control_freq=20, lerobot's LIBERO eval default
IMAGE_SIZE = 256  # as lerobot/libero; the policy resizes to 224
NOOP_EPS = 1e-4
DEMO_IDX = 0

FEATURES = {
    "observation.images.image": {
        "dtype": "image",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.images.image2": {
        "dtype": "image",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channels"],
    },
    "observation.state": {
        "dtype": "float32",
        "shape": (8,),
        "names": ["eef_x", "eef_y", "eef_z", "eef_ax", "eef_ay", "eef_az", "gripper_l", "gripper_r"],
    },
    "action": {
        "dtype": "float32",
        "shape": (7,),
        "names": ["dx", "dy", "dz", "dax", "day", "daz", "gripper"],
    },
}


def repo_name(task_idx: int) -> str:
    return f"libero_1shot_task-{task_idx:03d}"


def libero_task(task_idx: int) -> tuple[object, int, str]:
    """Return (suite, task_id in that suite, suite name) for a LIBERO-100 index."""
    if task_idx < 90:
        return benchmark.get_benchmark("libero_90")(), task_idx, "libero_90"
    return benchmark.get_benchmark("libero_10")(task_order_index=0), task_idx - 90, "libero_10"


_PROCESSOR = LiberoProcessorStep()


def frame_from_obs(obs: dict) -> dict[str, np.ndarray]:
    """Images and state as LiberoProcessorStep gives them to the policy at eval."""
    rs = obs["robot_state"]
    quat = torch.as_tensor(np.asarray(rs["eef"]["quat"])[None], dtype=torch.float32)
    axisangle = _PROCESSOR._quat2axisangle(quat)[0].numpy()
    state = np.concatenate([rs["eef"]["pos"], axisangle, rs["gripper"]["qpos"]]).astype(np.float32)
    return {
        "observation.images.image": np.ascontiguousarray(obs["pixels"]["image"][::-1, ::-1]),
        "observation.images.image2": np.ascontiguousarray(obs["pixels"]["image2"][::-1, ::-1]),
        "observation.state": state,
    }


def replay_demo(env: LiberoEnv, demo: h5py.Group) -> tuple[list[dict], bool, int]:
    """Render a demo by setting each recorded sim state; return (kept frames, success, number of no-ops dropped)."""
    sim_env = env._env
    sim_env.reset()
    states, actions = demo["states"][()], demo["actions"][()]
    frames, n_noops, prev_gripper, success = [], 0, None, False
    for state, action in zip(states, actions, strict=True):
        obs = env._format_raw_obs(sim_env.set_init_state(state))
        success = success or bool(sim_env.check_success())
        if np.linalg.norm(action[:-1]) < NOOP_EPS and prev_gripper is not None and action[-1] == prev_gripper:
            n_noops += 1
        else:
            frames.append({**frame_from_obs(obs), "action": action.astype(np.float32)})
        prev_gripper = action[-1]
    # Success is checked on every recorded state: the goal check can flicker on the last frames while the arm
    # pulls away (e.g. task 43's bowl is on the cabinet from frame 124, but the final state reads False).
    return frames, success, n_noops


def build_task(task_idx: int, root: Path, push: bool, overwrite: bool) -> dict:
    suite, task_id, suite_name = libero_task(task_idx)
    task = suite.get_task(task_id)
    demo_file = Path(get_libero_path("datasets")) / task.problem_folder / f"{task.name}_demo.hdf5"
    env = LiberoEnv(
        suite,
        task_id,
        suite_name,
        obs_type="pixels_agent_pos",
        observation_height=IMAGE_SIZE,
        observation_width=IMAGE_SIZE,
        init_states=False,
        control_freq=FPS,
    )
    env._ensure_env()

    demo_idx = DEMO_IDX
    with h5py.File(demo_file) as f:
        demo = f["data"][f"demo_{demo_idx}"]
        n_raw = len(demo["actions"])
        frames, success, n_noops = replay_demo(env, demo)
    env.close()
    print(f"task {task_idx} demo_{demo_idx}: {n_raw} steps, {n_noops} no-ops dropped, reaches goal={success}")
    if not success:
        raise RuntimeError(f"task {task_idx}: demo_{demo_idx} never reaches the goal in this sim")

    repo_id = f"{HF_USER}/{repo_name(task_idx)}"
    ds_root = root / repo_name(task_idx)
    if ds_root.exists():
        if not overwrite:
            raise FileExistsError(f"{ds_root} exists; pass --overwrite")
        shutil.rmtree(ds_root)
    ds = LeRobotDataset.create(
        repo_id, fps=FPS, features=FEATURES, root=ds_root, robot_type="panda", use_videos=False
    )
    for frame in frames:
        ds.add_frame({**frame, "task": task.language})
    ds.save_episode()
    ds.finalize()

    info = {
        "task_idx": task_idx,
        "suite": suite_name,
        "task_id": task_id,
        "task_name": task.name,
        "language": task.language,
        "demo_idx": demo_idx,
        "n_frames": len(frames),
        "n_noops_dropped": n_noops,
        "reaches_goal": success,
        "repo_id": repo_id,
    }
    (ds_root / "meta" / "libero_1shot_source.json").write_text(json.dumps(info, indent=2))
    if push:
        ds.push_to_hub(private=False, tags=["libero", "1shot", "pi05"])
    return info


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, required=True, help="Parent directory of the datasets")
    parser.add_argument("--tasks", type=int, nargs="*", default=TASK_INDICES, help="LIBERO-100 task indices")
    parser.add_argument("--push", action="store_true", help=f"Push each dataset to {HF_USER}/<name>, public")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    os.environ.setdefault("MUJOCO_GL", "egl")

    args.root.mkdir(parents=True, exist_ok=True)
    summary = [build_task(t, args.root, args.push, args.overwrite) for t in args.tasks]
    for row in summary:
        logging.info(json.dumps(row))


if __name__ == "__main__":
    main()
