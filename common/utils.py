import os
import random
import numpy as np
import torch
import torch.nn as nn

# stackoverflow.com/questions/57416925/best-practices-for-generating-a-random-seeds-to-seed-pytorch
def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def linear_init(layer: torch.nn.Linear, std=np.sqrt(2), bias=0.0):
    '''
    Initialize linear layer with orthagonal weights and constant bias
    '''
    with torch.no_grad():
        nn.init.orthogonal_(layer.weight, gain=std)
        nn.init.constant_(layer.bias, val=bias)
    return layer