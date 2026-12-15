"""Check M6 kinematics and scene integration without CUDA or a renderer."""
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from sim_dexee.m6_env import M6Env


def check_scene_initialization(env):
    # This combination produced 7,173 contacts when mj_forward ran at qpos0.
    env.objects.extend([79, 2, 421, 456, 289, 390, 566, 294, 206])
    poses = np.zeros((len(env.objects), 7))
    poses[:, 2] = np.arange(1, len(poses) + 1) * 0.5
    poses[:, 3] = 1
    env.objects_poses = poses.ravel().tolist()
    env.prepare_obj_mesh()
    env.initiate_mojoco()
    m, d = env.m, env.d
    # Check derived body positions, not just qpos, to verify the first forward pass.
    np.testing.assert_allclose(d.xpos[m.jnt_bodyid[-len(poses):]], poses[:, :3])
    np.testing.assert_allclose(d.xpos[m.body('tcp').id], env.far_hand_pos)
    assert d.ncon == 0 and not d.warning.number.any()
    print(f'Initial contacts with {len(poses)} separated objects = {d.ncon}')


def check_closure(model, targets, label, probe=False):
    """Measure the whole closing stroke, including transient fingertip crossings."""
    d = mujoco.MjData(model)
    d.mocap_pos[0, 2] = d.qpos[2] = 1
    mujoco.mj_forward(model, d)
    assert d.ncon == 0
    peak_mm = 0.0
    touched = False
    for target in targets:
        d.ctrl[:] = target * model.actuator_ctrlrange[:, 1]
        mujoco.mj_step(model, d)
        for contact in d.contact:
            names = [model.geom(i).name for i in contact.geom]
            if probe:
                touched |= 'probe' in names and contact.dist < 0
            elif any(name.startswith('th_') for name in names):
                touched |= any(name.startswith(('ff_', 'mf_', 'rf_', 'lf_')) for name in names)
            depth = -1000 * contact.dist
            limit = 2.0 if 'probe' in names else 1.0
            assert depth < limit, f'{label} {names} penetrated {depth:.3f} mm at {d.time:.3f} s'
            peak_mm = max(peak_mm, depth)
    assert touched, f'{label} did not exercise the intended contact'
    assert np.isfinite(d.qpos).all() and (d.qpos[7:] > 0.2).all()
    assert np.linalg.norm(d.qpos[:3] - d.mocap_pos[0]) < 0.01
    assert not d.warning.number.any()
    print(f'{label} peak penetration = {peak_mm:.3f} mm')


def check_m6():
    assets = Path(__file__).resolve().parents[1] / 'sim_dexee/hands_and_objects'
    hand = assets / 'CasiahandM6'
    urdf = mujoco.MjModel.from_xml_path(str(hand / 'm6.urdf'))
    model = mujoco.MjModel.from_xml_path(str(hand / 'hand.xml'))
    assert urdf.njnt == 11 and np.all(urdf.jnt_range[:, 1] > urdf.jnt_range[:, 0])
    assert (model.nq, model.nu, model.nmocap, model.neq) == (18, 6, 1, 6)
    # Do not overwrite the training process's M6_tmp.xml.
    with TemporaryDirectory() as tmp:
        for directory in ('assets', 'mesh', 'CasiahandM6'):
            (Path(tmp) / directory).symlink_to(assets / directory, target_is_directory=True)
        env = M6Env(str(assets) + '/', objects_path=tmp + '/')
        m = env.m
        assert m.geom(0).name == 'floor' and env.last_hand_geom_id == 12
        check_scene_initialization(env)
    names = [m.joint(i).name for i in m.actuator_trnid[:, 0]]
    assert names == [f'{f}_joint' for f in ('th_cmc', 'th_mcp', 'ff_mcp', 'mf_mcp',
                                            'rf_mcp', 'lf_mcp')]
    steps = round(2.5 / m.opt.timestep)
    check_closure(m, 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, steps + 1)), 'Slow close')
    check_closure(m, np.full(300, 0.9), '90% command')
    check_closure(m, np.ones(400), 'Full command')
    spec = mujoco.MjSpec.from_file(str(hand / 'hand.xml'))
    spec.worldbody.add_geom(name='probe', type=mujoco.mjtGeom.mjGEOM_SPHERE,
                            size=[0.02, 0, 0], pos=[0, 0, 0.98])
    check_closure(spec.compile(), np.ones(400), 'Fixed sphere', probe=True)
    print('M6 scene, actuator order, closure and TCP checks passed.')


if __name__ == '__main__':
    check_m6()
