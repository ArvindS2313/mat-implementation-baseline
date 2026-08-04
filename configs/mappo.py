from dataclasses import dataclass

# --------- Set up Argument Parser (Tyro) ---------- #
@dataclass
class Args:
    '''
    Defines all hyperparameters and settings used to create enviornment
    and train the MAPPO agents. Used with Tyro for seamless input.
    '''
    algorithm: str = "mappo"            # algorithm name for tensorboard logging
    env: str = "HalfCheetah"            # e.g., simple_spread_v3
    capture_video: bool = False         # should video be captured
    device: str = "mps"                 # device to use
    debugging: bool = True              # controls debug logging
    seeding: bool = True                # controls whether to seed the environment
    seed = 42 if seeding else None      # seed for reproducibility (if seeding)

    agent_conf: str | None = None       # configuration for MaMuJoCo enviornment (if any)
    num_cycles: int = 6000              # total number of cycles to train
    num_steps: int = 1000               # number of experiences each agent explores per env
    num_epochs: int = 10                # number of training iters per cycle
    episode_len: int = 1000             # max length of episode (depending on env)
    actor_batch_size: int = 1000        # number of experiences to train per epoch for actor
    critic_batch_size: int = 1000       # number of experiences to train per epoch for critic
    h_dim: int = 128                    # size of hidden dimension in MAPPO neural nets

    lr: float = 3e-4                    # learning rate
    gae_lambda: float = 0.95            # gae discount factor
    gamma: float = 0.99                 # reward discount factor
    clip_eps: float = 0.2               # epsilon used to clip gradient
    norm_eps: float = 1e-6              # epsilon used to normalize return & advantage
    var_clamp_eps: float = 1e-2         # epsilon used to clamp running variance
    norm_adv: bool = True               # should advantages be normalized (unit gaussian)
    clip_vloss: bool = False            # should value loss be clipped (not implemented)
    target_kl: float = 0.01             # distance between old and new policy when training
    max_grad_norm: float = 0.5          # clip global grad norm before each optimizer step
    upper_action_limit: float = 1       # upper limit posed by enviornment on action values
    lower_action_limit: float = -1      # lower limit posed by enviornment on action values

    entropy_coeff: float = 0.01         # coefficient for entropy loss
    vf_coeff: float = 0.5               # (currently unused) coefficient for value loss