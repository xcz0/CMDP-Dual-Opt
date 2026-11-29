"""Natural policy gradient with projected budget multiplier updates."""
from .common import policy_iterations


def solve(model, budgets, *, max_iter=500, log_every=1, eta=.5, dual_step=.02,
          normalize=False, checkpoints=()):
    """Optionally scale each cost by its budget and return prices in original units."""
    return policy_iterations(model, budgets, max_iter=max_iter, log_every=log_every,
                             eta=eta, dual_step=dual_step, natural=True, normalize=normalize,
                             checkpoints=checkpoints)
