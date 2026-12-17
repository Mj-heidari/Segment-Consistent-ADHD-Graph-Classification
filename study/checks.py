"""Small synthetic checks on the selected device before starting expensive fits."""
import torch
import numpy as np
from .fit import ARCH, alignment, pair_loss
from .explain import forward, quadrature, change, top_edges
from .validation import threshold
from .connectivity import dynamic


def preflight(device):
    torch.manual_seed(130)
    rng = np.random.default_rng(130)
    x = torch.as_tensor(np.stack([dynamic(rng.normal(size=(104,190)),24,4,3)
                                  for _ in range(4)]), device=device)
    groups = torch.tensor([2,2,6,6], device=device)
    assert x.shape == (4,2,3,190,190)
    assert torch.allclose(x,x.transpose(-1,-2))
    cut, ba = threshold(np.array([.1,.9,.2,.8]), np.array([0,1,0,1]), np.array([1,1,3,3]))
    assert ba == 1 and abs(cut-.5) < 1e-8
    for architecture in dict.fromkeys(ARCH.values()):
        model = architecture().to(device)
        logit, a, _ = model(x[:,0])
        b = model(x[:,1])[1]
        loss = logit.mean() + alignment(a,groups) + pair_loss(a,b,groups,True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        model.eval()
        maps, _, _ = quadrature(model,x[:2],4)
        with torch.no_grad():
            p = forward(model,x[:2])[0].sigmoid()
            shift = change(model,x[:2],p,top_edges(maps.mean(1)))
        if not np.isfinite(shift).all() or maps.shape != (2,2,17955):
            raise ValueError(f'Invalid synthetic output for {architecture.__name__}')
    print('Synthetic device and attribution checks passed.', flush=True)
