"""Model-agnostic meta-learning (Finn et al., ICML 2017)."""

import torch
import torch.nn.functional as F
from torch.func import functional_call


def adaptation_loss(prediction, label):
    """Smooth around zero. With the absolute error the gradient jumps whenever a
    residual changes its sign, and the meta-gradient is no guide for a real step."""
    return F.smooth_l1_loss(prediction, label, beta=0.5)


def adapt(model, params, x, y, steps: int, lr: float, create_graph: bool, loss_fn=adaptation_loss):
    """Gradient descent from `params` on the support set (x, y).

    With create_graph the result stays differentiable with respect to `params`,
    which the meta-gradient needs.
    """
    for _ in range(steps):
        loss = loss_fn(functional_call(model, params, (x,)), y)
        grads = torch.autograd.grad(loss, list(params.values()), create_graph=create_graph)
        params = {k: p - lr * g for (k, p), g in zip(params.items(), grads)}
    return params


def meta_step(model, optimizer, tasks, steps: int, lr: float, loss_fn=F.l1_loss, inner_loss=adaptation_loss) -> float:
    """One update of the starting point.

    Each task is (support x, support y, query x, query y) of one design. The
    model adapts to the support set, and the error on the query set after this
    adaptation is what the starting point is improved for.
    """
    optimizer.zero_grad()
    total = 0.0
    for sx, sy, qx, qy in tasks:
        fast = adapt(model, dict(model.named_parameters()), sx, sy, steps, lr, create_graph=True, loss_fn=inner_loss)
        loss = loss_fn(functional_call(model, fast, (qx,)), qy) / len(tasks)
        loss.backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total
