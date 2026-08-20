from datetime import datetime
import tyro

import torch
from torch.utils.tensorboard import SummaryWriter

from common.env import MaMuJoCoEnv
from common.buffer import MAPPORolloutBuffer
from common.utils import seed_everything
from models.mappo import MAPPO
from algos.mappo import MAPPOTrainer
from configs.mappo import Args


if __name__ == "__main__":
    args = tyro.cli(Args)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)

    # set up tensorboard statistics
    run_name = f"tests/runs/{args.algorithm}_env={args.env}_conf={args.agent_conf}_{datetime.now().strftime('%Y-%m-%d_%H:%M:%S')}"
    writer = SummaryWriter(run_name)

    # for debugging purposes, seed
    if args.seeding and args.seed is not None:
        print("Seeding to seed ", args.seed)
        seed_everything(args.seed)

    # set up parallelized MaMuJoCo enviornment
    mamujoco_env = MaMuJoCoEnv(
        scenario=args.env, show=args.capture_video,
        agent_conf=args.agent_conf,
        seed=args.seed if args.seeding else None
    )
    num_agents = mamujoco_env.num_agents

    # list of observation and action dimensions for each agent
    obs_dims = mamujoco_env.obs_dims
    action_dims = mamujoco_env.action_dims
    full_obs_dim = mamujoco_env.full_obs_dim

    # create MAPPO agent (shared actor/critic across all agents) and optimizer
    mappo = MAPPO(num_agents, obs_dims, full_obs_dim, action_dims, args.h_dim).to(device)
    optimizer = torch.optim.Adam(mappo.parameters(), lr=args.lr, eps=1e-5)

    # rollout buffer
    rollout = MAPPORolloutBuffer(args.num_steps, num_agents, mappo.max_obs_dim,
                            full_obs_dim, action_dims[0], device)

    # ------------- Training -------------
    trainer = MAPPOTrainer(mappo, rollout, mamujoco_env, optimizer, writer, args, device)
    trainer.train()

    mamujoco_env.close()
    writer.close()
