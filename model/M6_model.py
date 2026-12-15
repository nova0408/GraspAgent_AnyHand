from model.abstract_model import G, C
from model.Decoders import PoseSampler

M6_model_key = 'M6_model'
N_CONTROLS = 6
POSE_DIM = 8 + N_CONTROLS


class M6_G(G):
    def __init__(self):
        super().__init__(PoseSampler(n_joint=N_CONTROLS), POSE_DIM + 1)


class M6_D(C):
    def __init__(self):
        super().__init__(n_params=POSE_DIM)
