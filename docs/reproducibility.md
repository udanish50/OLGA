# Reproducibility

The paper evaluates MLP, CNN, Transformer, and Autoencoder models on the Kaggle Loan Approval Prediction dataset with 45,000 records and a 60/20/20 train/validation/test split. Selected settings reported: MLP LR 0.0005, 64 hidden units, 2 layers; CNN LR 0.001, 2 convolutional layers, 16 initial filters; Transformer LR 0.001, 2 heads, 2 layers, d_model=64; Autoencoder LR 0.001, bottleneck=32.

The paper's equations call the method one-sided but use symmetric finite differences. The implementation follows the equations, not the label. Epsilon is exposed because the paper specifies only a small positive step rather than a single numerical value in the visible algorithm.
