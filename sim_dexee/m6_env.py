from sim_dexee.allegro_hand_env import PositionControlledHandEnv


class M6Env(PositionControlledHandEnv):
    """Reuse the open-hand, position-control, lift and shake protocol."""

    def __init__(self, root, max_obj_per_scene=10, objects_path=None):
        self.hand_xml_file = 'CasiahandM6/hand.xml'
        super().__init__(root=root, max_obj_per_scene=max_obj_per_scene,
                         key='M6', objects_path=objects_path)
        self.default_finger_joints = [0.] * 11
        self.default_ctrl = [0.] * 6
