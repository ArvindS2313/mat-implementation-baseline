import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
import torch
import torch.nn as nn
from models.mat import MAT


# ----------------- Test shapes ----------------- #
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("B", [1, 10, 20, 30, 40, 50])
@pytest.mark.parametrize("act_dim", [1, 3, 5, 10])
def test_shapes(n, B, act_dim):
    perm = torch.arange(n)
    obs_dims = torch.randint(5, 15, (n,)).tolist()
    obs_list = [torch.randn(B, obs_dims[i]) for i in range(n)]
    mat = MAT(obs_dims, n, act_dim, 20, 5, 5)

    a, logp, v = mat.act(obs_list, perm)
    assert a.shape == (B, n, act_dim)
    assert logp.shape == (B, n)
    assert v.shape == (B, n)

    logp_eval, entropy, v_eval = mat.evaluate(obs_list, a, perm)
    assert logp_eval.shape == entropy.shape == v_eval.shape == (B, n)


# ------------------ Test `act` and `evaluate` ------------------ #
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("obs_dim", [10, 12])
@pytest.mark.parametrize("perm_fn", [torch.arange, torch.randperm], ids=["arange", "randperm"])
def test_act_evaluate_agree(n, perm_fn, obs_dim):
    '''
    Ensure when calling `act` then `evaluate` immediately after,
    everything should agree.
    '''
    B = 5
    perm = perm_fn(n)
    obs_list = [torch.randn(B, obs_dim) for _ in range(n)]
    mat = MAT([obs_dim for _ in range(n)], n, 5, 20, 5, 5)
    act, logp_act, v_act = mat.act(obs_list, perm)
    logp_eval, _, v_eval = mat.evaluate(obs_list, act, perm)
    assert torch.allclose(v_act, v_eval)
    assert torch.allclose(logp_act, logp_eval)

@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("perm_fn", [torch.arange, torch.randperm], ids=["arange", "randperm"])
def test_act_evaluate_agree_different_obs_dim(n, perm_fn):
    '''
    Ensure the same `act` and `evaluate` equality, now when observation
    dimensions are no longer uniform per agent.
    '''
    B = 5
    perm = perm_fn(n)
    obs_dims = torch.randint(5, 15, (n,)).tolist()
    obs_list = [torch.randn(B, obs_dims[i]) for i in range(n)]
    mat = MAT(obs_dims, n, 5, 20, 5, 5)
    act, logp_act, v_act = mat.act(obs_list, perm)
    logp_eval, _, v_eval = mat.evaluate(obs_list, act, perm)
    assert torch.allclose(v_act, v_eval)
    assert torch.allclose(logp_act, logp_eval)


# ------------------ Test causal masking ------------------ #
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("act_dim", [1, 3, 5, 10])
def test_causal_mask(n, act_dim):
    '''
    Ensures that when randomly modifying a built-up action at a position k,
    the resulting logits from before position k are the same as unmodified
    logits. 
    '''
    # build observation and shifted action
    obs_dims = [int(torch.randint(5, 10, (1,))) for _ in range(n)]
    o_hat = torch.randn(5, n, 20)
    actions = torch.randn(5, n, act_dim + 1)

    mat = MAT(obs_dims, n, act_dim, 20, 5, 5)
    mus = mat.decoder(actions, o_hat)
    for i in range(n):
        a2 = actions.clone()
        a2[:, i:, :] = torch.randn_like(a2[:, i:, :])
        mus2 = mat.decoder(a2, o_hat)
        assert torch.allclose(mus[:, :i, :], mus2[:, :i, :])
        assert not torch.allclose(mus[:, i:, :], mus2[:, i:, :])


if __name__ == "__main__":
    pytest.main([__file__])