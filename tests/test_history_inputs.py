import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openai_style import ignore_last_inputs, mlp

for forever in (False, True):
    torch.manual_seed(0)
    net = mlp(10, 64, 1, 1.0)
    ignore_last_inputs(net, 4, forever=forever)
    w, x = net[0].weight, torch.randn(256, 10)
    y = torch.cat([x[:, :6], torch.randn(256, 4)], 1)
    assert torch.equal(net(x), net(y)) and torch.allclose(w.norm(dim=1), torch.ones(64))
    opt = torch.optim.Adam(net.parameters(), lr=3e-4, eps=1e-5)
    for _ in range(50):
        opt.zero_grad()
        ((net(x)[:, 0] - x.sum(1)) ** 2).mean().backward()
        opt.step()
    assert torch.equal(net(x), net(y)) == forever and (w[:, -4:] == 0).all().item() == forever
print("ok")
