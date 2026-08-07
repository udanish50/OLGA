import numpy as np
from olga_xai import OLGA

w = np.array([2.0, -3.0, 0.5])
explainer = OLGA(lambda x: float(np.dot(w, x)), epsilon=1e-5)
attrs = explainer.explain(np.array([1.0, 2.0, 3.0]))
assert np.allclose(attrs, w, atol=1e-6)
print("OLGA smoke test passed.")
