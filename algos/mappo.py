import torch
import torch.nn as nn
import torch.nn.functional as f
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from common.buffer import MAPPORolloutBuffer
from common.env import MaMuJoCoEnv
from common.gae import compute_gae
from models.mappo import MAPPO


class MAPPOTrainer:
    '''
    Owns the MAPPO training algorithm: rollout 
    collection and PPO actor/critic updates
    '''
    def __init__(
        self,
        mappo: MAPPO,
        buffer: MAPPORolloutBuffer,
        env: MaMuJoCoEnv,
        optimizer: torch.optim.Optimizer,
        writer: SummaryWriter,
        hyperparams,
        device: torch.device,
    ):
        self.mappo = mappo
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

    def collect_rollout(self):
        '''
        Inferences from the current policy for `hyperparams.num_steps`
        environment steps, filling `self.rollout` with the collected experience.
        '''
        hyperparams = self.hyperparams

        for t in range(hyperparams.num_steps):
            self.cum_steps += 1

            obs_t = self.next_obs_t  # o_t, per-agent partial obs
            joint_obs_t = self.env.state().to(device=self.device, dtype=torch.float32)  # centralized/joint obs for critic

            # normalize obs and joint_obs
            obs_t = self.mappo.build_obs(obs_t)
            joint_obs_t = self.mappo.build_joint_obs(joint_obs_t)

            with torch.no_grad():
                actions, logprobs, _ = self.mappo.get_action(obs_t)  # a_t
                actions_clamped = actions.clamp(hyperparams.lower_action_limit, hyperparams.upper_action_limit)
                values = self.mappo.get_value(joint_obs_t.unsqueeze(0)).squeeze(0).expand(self.num_agents)

            next_obs, rewards, terminations, truncations = self.env.step(actions_clamped)
            self.next_obs_t = [o.to(device=self.device, dtype=torch.float32) for o in next_obs]
            rewards = rewards.to(device=self.device, dtype=torch.float32)
            terminations = terminations.to(device=self.device, dtype=torch.float32)
            truncations = truncations.to(device=self.device, dtype=torch.float32)

            # update rollout buffer
            self.buffer.insert(actions, logprobs, rewards, terminations, truncations, values, obs_t, joint_obs_t)
            episode_done = bool(torch.logical_or(terminations.bool(), truncations.bool()).all())

            # if a truncation or last step, store the would-be next value to be used in GAE
            if (episode_done and not bool(terminations.bool().all())) or t == hyperparams.num_steps - 1:
                with torch.no_grad():
                    boundary_joint_obs_t = self.env.state().to(device=self.device, dtype=torch.float32)
                    boundary_joint_obs_t = self.mappo.build_joint_obs(boundary_joint_obs_t, update=True)
                    bootstrap_value = self.mappo.get_value(boundary_joint_obs_t.unsqueeze(0)).squeeze()
                    boundary_obs_t = self.mappo.build_obs(self.next_obs_t, update=True)
                self.buffer.set_bootstrap(bootstrap_value, boundary_obs_t)

            # check if episode is done and log info
            if episode_done:
                self.last_return = self.buffer.pop_episode_return()
                self.writer.add_scalar("charts/episodic_return", self.last_return, self.cum_steps)
                next_obs, _ = self.env.reset()
                self.next_obs_t = [o.to(device=self.device, dtype=torch.float32) for o in next_obs]

    def update(self):
        '''
        Runs `hyperparams.num_epochs` epochs of PPO actor/critic updates over
        the rollout currently stored in `self.rollout` (assumes GAE has
        already been computed), returning mean loss/diagnostic stats.
        '''
        hyperparams = self.hyperparams

        value_losses = []
        policy_losses = []
        entropies = []
        approx_kls = []
        clipfracs = []

        for epoch in range(hyperparams.num_epochs):
            stop_training = False

            for obs_mb, actions_mb, logprobs_mb, advantages_mb in self.buffer.get_actor_batches(hyperparams.actor_batch_size):
                if hyperparams.norm_adv:
                    advantages_mb = (advantages_mb - advantages_mb.mean()) / (advantages_mb.std() + hyperparams.norm_eps)

                _, new_logprobs, entropy = self.mappo.get_action(obs_mb, actions_mb)

                # calculate policy ratio
                logratio = new_logprobs - logprobs_mb
                ratio = logratio.exp()

                # monitor approx_kl
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfrac = ((ratio - 1.0).abs() > hyperparams.clip_eps).float().mean()
                    # IMPORTANT: check if approx_kl is too big; if it is, break out
                    if approx_kl > hyperparams.target_kl:
                        stop_training = True
                        break

                # calculate loss for policy (actor)
                exp1 = ratio * advantages_mb
                exp2 = torch.clamp(ratio, 1 - hyperparams.clip_eps, 1 + hyperparams.clip_eps) * advantages_mb
                pg_loss = -torch.min(exp1, exp2).mean()
                actor_loss = pg_loss - hyperparams.entropy_coeff * entropy.mean()

                self.optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.mappo.parameters(), hyperparams.max_grad_norm)
                self.optimizer.step()

                # log stats
                policy_losses.append(actor_loss.item())
                entropies.append(entropy.mean().item())
                approx_kls.append(approx_kl.item())
                clipfracs.append(clipfrac.item())

            # critic training
            for joint_obs_mb, returns_mb in self.buffer.get_critic_batches(hyperparams.critic_batch_size):
                new_value = self.mappo.get_value(joint_obs_mb).squeeze(-1)
                value_loss = f.mse_loss(new_value, returns_mb)

                self.optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.mappo.parameters(), hyperparams.max_grad_norm)
                self.optimizer.step()

                # log stats
                value_losses.append(value_loss.item())

            if stop_training:
                break

        return {
            "value_loss": np.mean(value_losses),
            "policy_loss": np.mean(policy_losses),
            "entropy": np.mean(entropies),
            "approx_kl": np.mean(approx_kls),
            "clipfrac": np.mean(clipfracs),
        }

    def train(self):
        '''
        Main MAPPO training loop. For `hyperparams.num_cycles` cycles: collects
        a rollout, computes GAE, then trains the actor/critic.
        '''
        hyperparams = self.hyperparams

        next_obs, _ = self.env.reset(seed=hyperparams.seed if hyperparams.seeding else None)
        self.next_obs_t = [o.to(device=self.device, dtype=torch.float32) for o in next_obs]

        pbar = tqdm(range(hyperparams.num_cycles), desc="Training", unit="cycle")
        for cycle in pbar:
            self.buffer.reset()

            # -- Experience collection --
            pbar.set_postfix(phase="collecting experience", steps=self.cum_steps, episodic_return=f"{self.last_return:.2f}")
            self.collect_rollout()

            # -- Bootstrap / calculate GAE --
            pbar.set_postfix(phase="gae", steps=self.cum_steps, episodic_return=f"{self.last_return:.2f}")
            self.buffer.advantages, self.buffer.returns = compute_gae(
                self.buffer.rewards, self.buffer.values, self.buffer.next_values,
                self.buffer.terminations, self.buffer.truncations, self.buffer.dones,
                hyperparams.gamma, hyperparams.gae_lambda,
            )

            # -- Training --
            pbar.set_postfix(phase="training", steps=self.cum_steps, episodic_return=f"{self.last_return:.2f}")
            stats = self.update()

            # add running stats to tensorboard graph
            self.writer.add_scalar("losses/value_loss", stats["value_loss"], self.cum_steps)
            self.writer.add_scalar("losses/policy_loss", stats["policy_loss"], self.cum_steps)
            self.writer.add_scalar("losses/entropy", stats["entropy"], self.cum_steps)
            self.writer.add_scalar("losses/approx_kl", stats["approx_kl"], self.cum_steps)
            self.writer.add_scalar("charts/clipfrac", stats["clipfrac"], self.cum_steps)