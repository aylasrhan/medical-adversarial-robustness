# Adversarial Robustness of a CNN on Medical Images (PneumoniaMNIST)

A small preliminary study on how adversarial perturbations affect a medical image classifier,
and how much adversarial training helps. This is a first step toward my research interest in
trustworthy deep learning for healthcare imaging.

> **Scope note:** this study uses the public PneumoniaMNIST dataset (28x28 chest X-ray,
> binary classification) from [MedMNIST](https://medmnist.com/). It is **not** a multiple
> sclerosis study; it is a quick, reproducible testbed for the robustness methodology.

## Scenarios

| ID | Description |
|----|-------------|
| S1 | Train and evaluate a small CNN on clean data |
| S2 | Attack the trained model with FGSM and PGD (L-inf), measure accuracy drop |
| S3 | Adversarial training (clean + PGD examples), then repeat the same attacks |

## Run

```bash
pip install -r requirements.txt
python robustness_medmnist.py --epochs 10
```

Outputs `results.json` and `robustness_curve.png`. Runs in a few minutes on a free Colab GPU.

## Results

Balanced accuracy (%) on the PneumoniaMNIST test set (the test set is imbalanced, so balanced accuracy is reported; single run, seed 0, 10 epochs). `eps` is the L-inf perturbation size on pixels scaled to [0, 1].

| epsilon | Standard + FGSM | Standard + PGD | Adv. trained + FGSM | Adv. trained + PGD |
|---------|-----------------|----------------|---------------------|--------------------|
| 0.00 | 83.7 | 83.7 | 69.7 | 69.7 |
| 0.01 | 67.8 | 66.7 | 65.9 | 65.7 |
| 0.02 | 52.2 | 49.1 | 61.3 | 61.1 |
| 0.05 | 11.0 | 2.4 | 51.7 | 50.3 |
| 0.10 | 0.0 | 0.0 | 40.9 | 30.0 |

![Robustness curves](robustness_curve.png)

## Observations

- The standard model reaches 83.7% balanced accuracy on clean data but is very fragile: PGD with eps = 0.02 (about 5/255) drops it to 49.1%, and at eps = 0.05 it falls to 2.4%.
- Adversarial training (PGD, eps = 0.05) greatly improves robustness at larger perturbations (50.3% under PGD at eps = 0.05, versus 2.4% for the standard model).
- This robustness has a cost: clean balanced accuracy decreases from 83.7% to 69.7%.
- At the smallest perturbation (eps = 0.01) the two models behave similarly under attack (66.7% vs 65.7% under PGD); the benefit of adversarial training appears from eps = 0.02 onward.
- PGD is at least as strong as FGSM for both models, as expected for an iterative attack.

## Limitations

- Small 28x28 images and a small CNN; results may not transfer to full-resolution clinical MRI.
- Single seed and single dataset; no confidence intervals.
- White-box attacks only; no black-box attacks or gradient-masking checks.
- The clean-accuracy trade-off of adversarial training was not tuned (a single training epsilon of 0.05 was used).

## Setup details

- Model: 2 conv layers + 2 fully connected layers, Adam (lr 1e-3)
- Attacks: FGSM; PGD with 10 steps, step size eps/4, random start
- Adversarial training: PGD (7 steps), 50% clean / 50% adversarial per batch

## License

MIT
