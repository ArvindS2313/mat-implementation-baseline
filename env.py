import torch 
import gymnasium as gym
from gymnasium_robotics import mamujoco_v1


class MaMuJoCoEnv:
    '''
    Instantiates the MAMuJoCo enviornment wrapper 
    '''
    def __init__(self, 
                 scenario: str, show: bool,
                 agent_conf = None, seed = None
                 ):
        self.env = mamujoco_v1.parallel_env(
            scenario=scenario,
            agent_conf=agent_conf,
            render_mode="human" if show else None
        )
        self.seed = seed
        self.curr_step = 0
        self.max_steps = 1000
        self.agents = self.env.possible_agents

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
        obs = torch.stack([
            torch.as_tensor(obs[agent]) for agent in self.agents
        ])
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
        num_steps = 0
        while self.env.agents:
            actions = {agent: self.env.action_space(agent).sample() for agent in self.env.agents}
            obs, rewards, terminations, truncations, _ = self.env.step(actions)
            if num_steps % 20 == 0:
                show(obs)
                show(rewards)
            num_steps += 1 

        show(f"Finished {num_steps} steps")
