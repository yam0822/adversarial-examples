"""Train a small MNIST CNN, then break it with the attacks in attacks.py.

    python demo.py

Prints adversarial accuracy and attack-success rate as the FGSM perturbation
budget grows, runs iterative FGSM, and saves adversarial_examples.png showing
clean digits next to their adversarial versions and the model's new predictions.
"""
from __future__ import annotations

import os

import torch

from attacks import fgsm_attack, iterative_fgsm, evaluate_attack
from model import (SimpleCNN, get_mnist_loaders, train, accuracy,
                   MNIST_MEAN, MNIST_STD)

MODEL_PATH = "mnist_cnn.pth"


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1337)
    train_loader, test_loader = get_mnist_loaders()

    model = SimpleCNN().to(device)
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    else:
        print("Training model (1 epoch)...")
        train(model, train_loader, device, epochs=1)
        torch.save(model.state_dict(), MODEL_PATH)
    print(f"Clean test accuracy: {accuracy(model, test_loader, device):.2%}\n")

    images, labels = next(iter(test_loader))
    images, labels = images.to(device), labels.to(device)
    model.eval()

    print("FGSM, accuracy as the perturbation budget grows:")
    print(f"{'epsilon':>8} | {'adv acc':>8} | {'success':>8} | {'conf drop':>9} | {'L2':>6}")
    print("-" * 52)
    for eps in (0.10, 0.20, 0.30, 0.50, 0.70, 1.00):
        adv = fgsm_attack(model, images, labels, epsilon=eps)
        m = evaluate_attack(model, images, adv, labels)
        print(f"{eps:>8.2f} | {m['adversarial_accuracy']:>7.1%} | "
              f"{m['attack_success_rate']:>7.1%} | {m['avg_confidence_drop']:>9.3f} | "
              f"{m['avg_l2_perturbation']:>6.2f}")

    adv = iterative_fgsm(model, images, labels, epsilon=0.50, num_iter=10, random_start=True)
    m = evaluate_attack(model, images, adv, labels)
    print(f"\nIterative FGSM (epsilon=0.50, 10 steps): adversarial accuracy "
          f"{m['adversarial_accuracy']:.1%}, success {m['attack_success_rate']:.1%}, "
          f"L2 {m['avg_l2_perturbation']:.2f}")

    save_grid(images, adv, model, device)


def save_grid(clean, adv, model, device, n=8, path="adversarial_examples.png") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(install matplotlib to also save the clean-vs-adversarial image)")
        return
    mean = torch.tensor(MNIST_MEAN, device=device).view(1, -1, 1, 1)
    std = torch.tensor(MNIST_STD, device=device).view(1, -1, 1, 1)
    with torch.no_grad():
        clean_pred, adv_pred = model(clean).argmax(1), model(adv).argmax(1)
    fig, axes = plt.subplots(2, n, figsize=(n * 1.3, 3))
    for i in range(n):
        for row, (batch, pred, tag) in enumerate(
                ((clean, clean_pred, "clean"), (adv, adv_pred, "adv"))):
            img = (batch[i] * std + mean).clamp(0, 1).squeeze().cpu().numpy()
            axes[row][i].imshow(img, cmap="gray")
            axes[row][i].axis("off")
            axes[row][i].set_title(f"{tag}: {pred[i].item()}", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
