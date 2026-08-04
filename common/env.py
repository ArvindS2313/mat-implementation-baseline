import torch
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box
from gymnasium_robotics import mamujoco_v1

class MaMuJoCoEnv:
    '''
    Instantiates the MAMuJoCo enviornment wrapper
    '''
    def __init__(self,
                 scenario: str, show: bool,
                 agent_conf = None, seed = None
                 ):
        '''
        Note the following assumptions:
            - all action spaces are continuous (Box)
            - all observation spaces are continuous (Box)
        '''
        self.env = mamujoco_v1.parallel_env(
            scenario=scenario,
            agent_conf=agent_conf,
            render_mode="human" if show else None
        )
        self.seed = seed
        self.curr_step = 0
        self.max_steps = 1000
        self.agents = self.env.possible_agents

        for agent in self.agents:
            assert isinstance(self.env.action_space(agent), Box), "action spaces must be continuous (box)"
            assert isinstance(self.env.observation_space(agent), Box), "observation spaces must be continuous (box)"

        self.num_agents = len(self.agents)
        self.obs_dims = [int(np.prod(self.env.observation_space(agent).shape)) for agent in self.agents]
        self.action_dims = [int(np.prod(self.env.action_space(agent).shape)) for agent in self.agents]
        self.full_obs_dim = int(np.prod(self.env.state().shape))  # joint/centralized obs = MaMuJoCo global state


    def reset(self, seed=None):
        '''
        Resets the enviornment, returning a list of per-agent obs tensors.
        '''
        obs, info = self.env.reset(seed=seed)
        obs = [torch.as_tensor(obs[agent]) for agent in self.agents]
        return obs, info

    def state(self):
        ''' Centralized/global state used by the critic '''
        return torch.as_tensor(self.env.state())

    @torch.no_grad()
    def step(self, actions, reset=False):
        '''
        Takes a step in the enviornment
        Returns observation, return, term, and trunc
        '''
        if reset:
            self.env.reset()

        actions_dict = {agent: actions[i].cpu().numpy() for i, agent in enumerate(self.agents)}
        obs, rewards, terminations, truncations, info = self.env.step(actions_dict)
        obs = [torch.as_tensor(obs[agent]) for agent in self.agents]
        rewards, terminations, truncations = (
            torch.stack([torch.as_tensor(item[agent], dtype=torch.float64) for agent in self.agents])
            for item in (rewards, terminations, truncations)
        )
        return (obs, rewards, terminations, truncations)

    def close(self):
        self.env.close()

    def perform_test_simulation(self, debugging=True):
        '''
        Tester method: runs max_steps steps of env
        '''
        show = print if debugging else lambda *args: None

        obs, _ = self.env.reset(seed=self.seed)
        for agent in self.agents:
            show(f"Agent: {agent}, Obs: {obs[agent].shape}, Action Space: {self.env.action_space(agent).shape}")
        s = self.env.state()
        print(f"Joint Obs: {s.shape}")

        num_steps = 0
        while self.env.agents:
            actions = {agent: self.env.action_space(agent).sample() for agent in self.env.agents}
            obs, rewards, terminations, truncations, _ = self.env.step(actions)
            if num_steps % 20 == 0:
                show(obs)
                show(rewards)
            num_steps += 1

        show(f"Finished {num_steps} steps")