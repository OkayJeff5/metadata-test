import numpy as np

def generate_synthetic_data(num_samples=1000, num_features=10, num_classes=3):
    X = np.random.rand(num_samples, num_features)
    y = np.random.randint(0, num_classes, num_samples)
    return X, y
