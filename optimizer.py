
import torch
from torch.optim import Optimizer


def history_weights(size, order, *, device=None, dtype=None):
    if size < 1 or order <= 0 or order == 1:
        raise ValueError('size >= 1 and positive order != 1 are required')
    lags = torch.arange(1, size + 1, device=device, dtype=torch.float64)
    masses = (lags + 1).pow(1 - order) - lags.pow(1 - order)
    weights = masses / masses.sum()
    return weights.to(dtype=dtype or torch.float32)


class HybridCaputoSGD(Optimizer):


    def __init__(self, params, lr=0.002, alpha=0.8, hist_size=5, beta=0.1):
        if lr < 0 or hist_size < 1 or beta < 0 or alpha <= 0 or alpha == 1:
            raise ValueError('invalid learning rate, order, window, or correction strength')
        super().__init__(params, dict(lr=lr, alpha=alpha, hist_size=hist_size, beta=beta))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad.detach().clone()
                history = self.state[parameter].setdefault('grad_hist', [])
                window = min(len(history), group['hist_size'])
                direction = gradient.clone()
                if window:
                    weights = history_weights(window, group['alpha'],
                                              device=gradient.device, dtype=gradient.dtype)
                    correction = torch.zeros_like(gradient)
                    for j, weight in enumerate(weights, start=1):
                        correction.add_(gradient - history[-j], alpha=weight.item())
                    direction.add_(correction, alpha=group['beta'])
                parameter.add_(direction, alpha=-group['lr'])
                history.append(gradient)
                if len(history) > group['hist_size']:
                    history.pop(0)
        return loss
