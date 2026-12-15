from pathlib import Path

import torch
import torch.nn.functional as F

from Configurations.config import device
from model.M6_model import M6_G, M6_D, M6_model_key, N_CONTROLS
from sim_dexee.m6_env import M6Env
from training.abstract_training_module import AbstractGraspAgentTraining
from training.sample_random_grasp import random_unit_circle
from utils.args import get_args
from utils.quat_operations import grasp_frame_to_quat

ASSETS = str(Path(__file__).resolve().parents[1] / 'sim_dexee/hands_and_objects') + '/'


def sample_m6(size):
    approach = torch.randn(size, 3, device=device)
    approach[:, 2] = -approach[:, 2].abs() - 0.5
    offset = torch.randn_like(approach)
    offset[:, :2] /= 3
    offset[:, 2] = 0.35 * offset[:, 2] - 0.65
    # Bias exploration towards opposed thumb and flexed fingers.
    fingers = torch.rand(size, N_CONTROLS, device=device) * 0.25 + 0.25
    fingers[:, 0] = torch.rand(size, device=device) * 0.2 + 0.3
    return torch.cat((F.normalize(approach, dim=1), random_unit_circle(size),
                      offset, fingers), dim=1)


def m6_options(env):
    limits = torch.as_tensor(env.m.actuator_ctrlrange.copy(), device=device, dtype=torch.float32)
    # TCP +Z -> world -Z by a half turn about X (MuJoCo wxyz).
    default = limits.new_tensor([0., 1., 0., 0.])

    def process_pose(target_point, target_pose, view=False):
        quat = grasp_frame_to_quat(target_pose[:3], target_pose[3:5], default)
        unit = (target_pose[8:] + 0.5).clamp(0, 1)
        ctrl = torch.lerp(limits[:, 0], limits[:, 1], unit)
        point = torch.as_tensor(target_point, device=target_pose.device) + target_pose[5:8] / 30
        return quat.tolist(), ctrl.tolist(), point.detach().cpu().numpy()

    return dict(sampler_policy_model=M6_G, critic_model=M6_D, model_key=M6_model_key,
                randomization_unit=sample_m6, process_pose=process_pose, n_joints=N_CONTROLS)


class M6Training(AbstractGraspAgentTraining):
    def __init__(self, args):
        env = M6Env(ASSETS)
        super().__init__(args=args, **m6_options(env), train_policy_only=False)
        self.sim_env = env


    def pose_interpolation(self, gripper_pose, annealing_factor):
        # Avoid mixing untrained predictions into the first reference grasps.
        if not len(self.DDM):
            return sample_m6(gripper_pose[0, 0].numel()).reshape(
                *gripper_pose.shape[-2:], -1).permute(2, 0, 1).unsqueeze(0)
        return super().pose_interpolation(gripper_pose, annealing_factor)


if __name__ == '__main__':
    args = get_args()
    trainer = M6Training(args)
    trainer.initialize()
    try:
        for start in range(0, args.steps, 10):
            trainer.begin(iterations=min(10, args.steps - start))
    finally:
        if trainer.sim_env.renderer is not None:
            trainer.sim_env.renderer.close()
