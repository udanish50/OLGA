# OLGA

Implementation of **One-sided Linear Gradient Approximation (OLGA)** from *Finite-Difference Approximation for Explaining Neural Network Predictions in Financial Credit Evaluation*.

Despite the name "one-sided," the equations and Algorithm 1 in the paper use **symmetric/central finite differences**: each feature is perturbed by `+epsilon` and `-epsilon`, and the attribution is `(f(x+)-f(x-))/(2*epsilon)`. This repository follows the published equations exactly.

## Quick start

```python
import numpy as np
from olga_xai import OLGA

model = lambda x: 2 * x[0] - 3 * x[1]
print(OLGA(model, epsilon=1e-4).explain(np.array([1.0, 2.0])))
```

OLGA requires `2d` forward evaluations for `d` input features and is deterministic for a deterministic prediction function.

## Paper experiment support

The package includes compact PyTorch MLP, 1-D CNN, Transformer, and Autoencoder-classifier architectures corresponding to the four architecture families evaluated in the paper. The publication used the public Kaggle Loan Approval Prediction dataset (45,000 records) with a 60/20/20 split. Data are not redistributed here.

Reported selected model settings are documented in `docs/reproducibility.md`.

## Publication

Memoona Aziz, Muhammad Umair Danish, Katarina Grolinger, Umair Rehman, Farkhund Iqbal, **Finite-Difference Approximation for Explaining Neural Network Predictions in Financial Credit Evaluation**, AMLDS 2025, DOI `10.1109/AMLDS63918.2025.11159472`.

## License

MIT for code. The IEEE PDF and dataset are not included.
