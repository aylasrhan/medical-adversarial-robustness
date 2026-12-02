"""
Adversarial robustness of a small CNN on PneumoniaMNIST (MedMNIST).

Scenarios
  S1: train and evaluate on clean data (baseline)
  S2: attack the baseline with FGSM and PGD, measure accuracy drop
  S3: adversarial training (clean + PGD examples), re-evaluate under the same attacks

Usage:  python robustness_medmnist.py --epochs 10
"""
import argparse
import json
import random

import matplotlib
import medmnist
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from medmnist import INFO
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SmallCNN(nn.Module):
    def __init__(self, n_classes=2):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, n_classes)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  # 28 -> 14
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  # 14 -> 7
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc2(x)


def get_loaders(batch_size):
    cls = getattr(medmnist, INFO["pneumoniamnist"]["python_class"])
    tf = T.ToTensor()  # pixels in [0, 1]
    train = cls(split="train", transform=tf, download=True)
    test = cls(split="test", transform=tf, download=True)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(test, batch_size=256, shuffle=False),
    )


# ----------------------------- attacks -----------------------------
def fgsm(model, x, y, eps):
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    grad = torch.autograd.grad(loss, x)[0]
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, alpha, steps):
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)
    return x_adv.detach()


# --------------------------- train / eval ---------------------------
def train(model, loader, epochs, adv_eps=None, pgd_steps=7):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(epochs):
        total, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.view(-1).long().to(DEVICE)
            if adv_eps is not None:
                model.eval()
                x_adv = pgd(model, x, y, adv_eps, adv_eps / 4, pgd_steps)
                model.train()
                x = torch.cat([x, x_adv])
                y = torch.cat([y, y])
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        print(f"  epoch {ep + 1}/{epochs}  loss {total / n:.4f}")
    return model


def evaluate(model, loader, attack=None, eps=0.0):
    """Returns (accuracy, balanced accuracy) in percent."""
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.view(-1).long().to(DEVICE)
        if attack == "fgsm" and eps > 0:
            x = fgsm(model, x, y, eps)
        elif attack == "pgd" and eps > 0:
            x = pgd(model, x, y, eps, eps / 4, 10)
        with torch.no_grad():
            preds.append(model(x).argmax(1).cpu())
        labels.append(y.cpu())
    p, l = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    acc = float((p == l).mean() * 100)
    bacc = float(np.mean([(p[l == c] == c).mean() for c in np.unique(l)]) * 100)
    return acc, bacc


def run_attacks(model, loader, eps_list):
    out = {"fgsm": {}, "pgd": {}}
    for attack in out:
        for eps in eps_list:
            acc, bacc = evaluate(model, loader, attack, eps)
            out[attack][str(eps)] = {"acc": acc, "bacc": bacc}
            print(f"  {attack.upper():5s} eps={eps:<5}  acc {acc:5.1f}  bal.acc {bacc:5.1f}")
    return out


def plot(results, eps_list, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, attack in zip(axes, ["fgsm", "pgd"]):
        for name, label in [("standard", "Standard training"), ("adv_trained", "Adversarial training")]:
            ys = [results[name][attack][str(e)]["bacc"] for e in eps_list]
            ax.plot(eps_list, ys, marker="o", label=label)
        ax.set_title(attack.upper())
        ax.set_xlabel("epsilon (L-inf, pixel range [0,1])")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Balanced accuracy (%)")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--adv-eps", type=float, default=0.05, help="epsilon used for adversarial training")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    print(f"Device: {DEVICE}")
    train_loader, test_loader = get_loaders(args.batch_size)
    eps_list = [0.0, 0.01, 0.02, 0.05, 0.1]
    results = {}

    print("\n[S1] Standard training on clean data")
    std = train(SmallCNN().to(DEVICE), train_loader, args.epochs)
    print("[S2] Attacking the standard model")
    results["standard"] = run_attacks(std, test_loader, eps_list)

    print(f"\n[S3] Adversarial training (PGD, eps={args.adv_eps})")
    adv = train(SmallCNN().to(DEVICE), train_loader, args.epochs, adv_eps=args.adv_eps)
    print("[S3] Attacking the adversarially trained model")
    results["adv_trained"] = run_attacks(adv, test_loader, eps_list)

    results["config"] = vars(args)
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
    plot(results, eps_list, "robustness_curve.png")
    print("\nSaved results.json and robustness_curve.png")


if __name__ == "__main__":
    main()
