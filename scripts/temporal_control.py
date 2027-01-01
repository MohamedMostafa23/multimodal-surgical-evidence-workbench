"""CPU direction control on new noisy sequences paired with their exact reversals."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from surgical_workbench.temporal import TemporalTransformer, multi_positive_loss


def pairs(count, generator):
    # A shared background and a changing first coordinate, plus independent noise.
    x = torch.randn(count, 4, 16, generator=generator) * 0.06
    x[:, :, 0] += torch.linspace(-1, 1, 4)
    x[:, :, 1] += 1
    x = F.normalize(x, dim=-1)
    return torch.cat((x, x.flip(1)))


def run(config, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train, test = pairs(32, generator), pairs(64, generator)
    queries = torch.eye(16)[2:4]
    mask = torch.arange(2)[:, None] == (torch.arange(len(train)) >= len(train)//2).long()
    model = TemporalTransformer(16, config["window_frames"], **config["transformer"])
    settings = config["training"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    for _ in range(settings["epochs"]):
        optimizer.zero_grad()
        loss = multi_positive_loss(queries @ model(train).T, mask, settings["temperature"])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        means = F.normalize(test.mean(dim=1), dim=-1)
        forward, reverse = means.chunk(2)
        torch.testing.assert_close(forward, reverse, atol=1e-6, rtol=0)
        scores = queries @ model(test).T
        a, b = scores.chunk(2, dim=1)
        correct = (a[0] > b[0]) & (b[1] > a[1])
        return {"seed": seed, "pairs": len(correct), "both_correct": int(correct.sum()),
                "max_mean_difference": float((forward - reverse).abs().max())}


if __name__ == "__main__":
    torch.set_num_threads(1)
    config = json.loads(Path("configs/temporal-v2.json").read_bytes())
    print(json.dumps([run(config, seed) for seed in config["training_seeds"]], indent=2))
