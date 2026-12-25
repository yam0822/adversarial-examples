# Adversarial Examples

Pure-PyTorch implementations of adversarial attacks that fool image classifiers by adding
perturbations too small to change what a human sees. I wrote these while studying adversarial
machine learning and AI red teaming (HackTheBox COAE).

![Clean MNIST digits on top, their adversarial versions below with the model's new predictions](adversarial_examples.png)

The attacks are in [`attacks.py`](attacks.py) and depend only on `torch`. The rest of the repo is a
small standard MNIST classifier so you can watch them work.

## The attacks

| Function | Attack | Idea |
|---|---|---|
| `fgsm_attack` | Fast Gradient Sign Method | One step along the sign of the loss gradient w.r.t. the input. Fast, and the baseline every other evasion attack builds on. |
| `fgsm_pixel_space` | FGSM in pixel space | Same idea, but it takes images in `[0,1]` and handles normalization internally, so the perturbation budget is a real pixel budget instead of a normalized one. |
| `iterative_fgsm` | Iterative FGSM (Basic Iterative Method) | Many small signed steps, each projected back into the L-infinity ball, with optional random start. Stronger than one-shot FGSM for the same budget. |
| `evaluate_attack` | Metrics | Reports clean vs adversarial accuracy, attack-success rate (among originally-correct samples), confidence drop, and L2 / L-infinity perturbation size. |

Both targeted and untargeted modes are supported, and perturbations are clamped to the valid input
range so the adversarial images stay well-formed.

## Results

One epoch on MNIST, measured on a test batch. Clean accuracy is **98.5%**; FGSM pulls it apart as the
L-infinity budget (normalized space) grows:

| epsilon | adversarial accuracy | attack success |
|---:|---:|---:|
| 0.10 | 99.2% | 0.8% |
| 0.20 | 95.3% | 4.7% |
| 0.30 | 93.0% | 7.0% |
| 0.50 | 68.0% | 32.0% |
| 0.70 | 45.3% | 54.7% |
| 1.00 | 7.8% | 92.2% |

Iterative FGSM is stronger for the same budget: at epsilon 0.50 it drops accuracy to **53%** (success
47%) versus FGSM's 68%.

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

`demo.py` trains the classifier (one epoch, cached to `mnist_cnn.pth`), runs the attacks across a
range of budgets, prints the table above, and saves `adversarial_examples.png`.

## Files

- `attacks.py` — the attack implementations and metrics (the point of the repo)
- `model.py` — a compact CNN, MNIST loaders, and a short training loop
- `demo.py` — trains the model, runs the attacks, writes the figure
