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
        self.max_steps = 1000

    def close(self):
        self.env.close()

    def perform_test_simulation(self, debugging=True):
        '''
        Tester method: runs max_steps steps of env
        '''
        show = print if debugging else lambda *args: None

        obs, _ = self.env.reset(seed=self.seed)
        while self.env.agents:
            actions = {agent: self.env.action_space(agent).sample() for agent in self.env.agents}
            obs, rewards, terminations, truncations, _ = self.env.step(actions)
            show(actions)
            show(obs)

        show(f"Finished {self.max_steps} steps")

