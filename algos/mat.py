import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from common.buffer import MATRolloutBuffer
from common.env import MaMuJoCoEnv
from models.mat import MAT

class MATTrainer:
    '''
    Owns the MAT training algorithm: rollout collection, 
    encoder/decoder forward and updates, loss calculations
    '''
    def __init__(
        self, 
        mat: MAT,
        buffer: MATRolloutBuffer,
        env: MaMuJoCoEnv,
        optimizer: torch.optim.Optimizer,
        writer: SummaryWriter,
        hyperparams,
        device: torch.Device
    ):
        self.mat = mat
        self.buffer = buffer
        self.env = env
        self.optimizer = optimizer
        self.writer = writer
        self.hyperparams = hyperparams
        self.device = device
        self.num_agents = env.num_agents

        self.cum_steps = 0
        self.last_return = float("nan")
        self.next_obs_t = None

    def compute_encoder_targets(self):
        '''
        Uses `self.frozen_encoder` to calculate encoder value
        targets. Uses TD(0) means of approximation.
        '''

    def update(self):
        pass 



