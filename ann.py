import numpy as np

def preprocess_input(x):
    x_orig = np.array(x, dtype=np.float32)

    # Normalize pixels to [0, 1]
    x_orig /= 255.0

    # Flatten for NN processing
    x_flattened = x_orig.reshape(x_orig.shape[0], -1).T     # (784, m)

    X = x_flattened
    return X

def sigmoid(z):
    """
    Compute the sigmoid of z

    Arguments:
    z -- A scalar or numpy array of any size.

    Return:
    s -- sigmoid(z)
    """
    s = 1 / (1 + np.exp(-z))
    return s

def forward_propagation(X: np.ndarray, parameters):
    """
    Argument:
    X -- input data of size (n_x, m)
    parameters -- python dictionary containing your parameters (output of initialization function)

    Returns:
    A2 -- The sigmoid output of the second activation
    cache -- a dictionary containing "Z1", "A1", "Z2" and "A2"
    """
    W1 = parameters.get("W1")
    b1 = parameters.get("b1")
    W2 = parameters.get("W2")
    b2 = parameters.get("b2")

    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)

    assert A2.shape[1] == X.shape[1]
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}

    return A2, cache


def predict(parameters, X):
    A2, _ = forward_propagation(X, parameters)
    predictions = A2
    value = np.argmax(predictions, axis=0)
    probabilities = predictions / np.sum(predictions) * 100

    return value, probabilities