from sklearn.neural_network import MLPClassifier


def build_model(hidden_layer_sizes=(16, 8)):
    return MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        max_iter=500,
        random_state=42,
    )