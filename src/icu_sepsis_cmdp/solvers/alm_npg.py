"""Inequality augmented Lagrangian with natural-gradient inner iterations."""
from .common import policy_iterations


def solve(model, budgets, *, max_iter=100, log_every=1, eta=.5, rho=.2, inner_steps=5,
          normalize=False, checkpoints=()):
    """Optionally scale each cost by its budget and return prices in original units."""
    return policy_iterations(model, budgets, max_iter=max_iter, log_every=log_every,
                             eta=eta, dual_step=rho, inner_steps=inner_steps,
                             natural=True, augmented=True, normalize=normalize,
                             checkpoints=checkpoints)
