"""Inspect M6 and CasiaHand at the same scale, without loading the training stack.

    python -m test_board.view_hands
    python -m test_board.view_hands --hand m6 --pose open
    MUJOCO_GL=egl python -m test_board.view_hands --pose closed --save hands.png
"""

import argparse
import math
import threading
import time
from pathlib import Path

import mujoco as mj


ASSETS = Path(__file__).resolve().parents[1] / "sim_dexee" / "hands_and_objects"
# Rotate the palm towards -Y, fingers towards +Z. Align the middle MCP joints.
# The free root and mocap target must move together to preserve the TCP weld.
HANDS = {
    "m6": ("CasiahandM6/hand.xml", "M6", (1, 1, 0, 0), (-0.002, -0.053, -0.001)),
    "casia": ("CasiaHand/hand_s.xml", "CasiaHand", (1, -1, 1, -1), (0.007, -0.088, 0.002)),
}


def build_model(hand):
    scene = mj.MjSpec.from_string("""
        <mujoco model="GraspAgent hands">
          <visual>
            <global offwidth="1280" offheight="800" fovy="34"/>
            <headlight ambient=".35 .35 .4" diffuse=".4 .4 .4" specular=".12 .12 .12"/>
          </visual>
          <asset>
            <texture type="skybox" builtin="gradient" width="128" height="768"
                     rgb1=".22 .29 .39" rgb2=".055 .075 .11"/>
          </asset>
          <worldbody>
            <light type="directional" dir=".6 .5 -1" diffuse=".58 .55 .5" castshadow="false"/>
          </worldbody>
        </mujoco>
    """)
    selected = [("m6", -0.12), ("casia", 0.12)] if hand == "both" else [(hand, 0)]
    for key, shift in selected:
        xml, label, quat, (x, y, z) = HANDS[key]
        spec = mj.MjSpec.from_file(str(ASSETS / xml))
        # Both models use implicitfast and elliptic cones. Share one solver for display.
        scene.option.integrator = spec.option.integrator
        scene.option.cone = spec.option.cone
        scene.option.noslip_iterations = max(scene.option.noslip_iterations, spec.option.noslip_iterations)
        scene.option.impratio = max(scene.option.impratio, spec.option.impratio)
        frame = scene.worldbody.add_frame(pos=(x + shift, y, z), quat=quat)
        scene.attach(spec, prefix=label + "/", frame=frame)
    model = scene.compile()
    # The original CasiaHand contact pads overlap its visual meshes. Put them
    # in the collision group for display only, leaving all contacts enabled.
    for i, body_id in enumerate(model.geom_bodyid):
        if model.body(body_id).name.startswith("CasiaHand/") and model.geom_contype[i]:
            model.geom_group[i] = 3
    return model


def aim(camera, hand):
    camera.lookat[:] = [0, 0, -0.015]
    camera.distance = {"both": 0.59, "m6": 0.42, "casia": 0.5}[hand]
    camera.azimuth = 90
    camera.elevation = -10


def show(model, data, hand, pose):
    from mujoco import viewer

    toggle = threading.Event()

    def on_key(key):
        if key == 32:  # Space
            toggle.set()

    title = "M6 (left)    /    CasiaHand (right)" if hand == "both" else HANDS[hand][1]
    animate = pose == "auto"
    phase = math.pi if pose == "closed" else 0.0
    dt = model.opt.timestep
    existing = set(threading.enumerate())
    with viewer.launch_passive(model, data, key_callback=on_key,
                               show_left_ui=False, show_right_ui=not animate) as window:
        viewer_threads = set(threading.enumerate()) - existing
        with window.lock():
            aim(window.cam, hand)
        previous_mode = None
        previous = time.monotonic()
        while window.is_running():
            start = time.monotonic()
            if toggle.is_set():
                animate = not animate
                toggle.clear()
            if previous_mode != animate:
                mode = "Auto" if animate else "Manual (Shift+Tab: controls)"
                window.set_texts((mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_TOP,
                                  title, f"{mode}    Space: switch mode"))
                previous_mode = animate
            steps = min(50, int((start - previous) / dt))
            with window.lock():
                if animate:
                    phase += 2 * math.pi * steps * dt / 5
                    data.ctrl[:] = (0.5 - 0.5 * math.cos(phase)) * model.actuator_ctrlrange[:, 1]
                if steps:
                    mj.mj_step(model, data, nstep=steps)
            previous += steps * dt
            window.sync()
            time.sleep(max(0, 1 / 60 - (time.monotonic() - start)))
    # close() only requests shutdown. Let GLFW release its context before Python exits.
    for thread in viewer_threads:
        thread.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description="Inspect M6 and CasiaHand in MuJoCo")
    parser.add_argument("--hand", choices=("both", *HANDS), default="both")
    parser.add_argument("--pose", choices=("auto", "open", "closed"), default="auto",
                        help="Cycle the actuators, or start in manual mode")
    parser.add_argument("--save", type=Path, help="Render a still image instead of opening the viewer")
    args = parser.parse_args()
    model = build_model(args.hand)
    data = mj.MjData(model)
    if args.pose == "closed":
        data.ctrl[:] = model.actuator_ctrlrange[:, 1]
        mj.mj_step(model, data, nstep=400)
    mj.mj_forward(model, data)
    if args.save:
        from PIL import Image

        camera = mj.MjvCamera()
        aim(camera, args.hand)
        with mj.Renderer(model, height=800, width=1280) as renderer:
            renderer.update_scene(data, camera=camera)
            Image.fromarray(renderer.render()).save(args.save)
    else:
        show(model, data, args.hand, args.pose)


if __name__ == "__main__":
    main()
