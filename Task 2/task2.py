import numpy as np
import pandas as pd

min_values = None
max_values = None
origin_map = {"Torgersen": 0, "Biscoe": 1, "Dream": 2}
class_names = ["Adelie", "Chinstrap", "Gentoo"]
feature_names = ["CulmenLength", "CulmenDepth", "FlipperLength", "OriginLocation", "BodyMass"]

def load_and_preprocess_data():
    global min_values, max_values
    data = pd.read_csv("penguins.csv", na_values="NA")
    data = data.dropna().drop_duplicates()
    data["OriginLocation"] = data["OriginLocation"].map(origin_map)

    train_x, train_y, test_x, test_y = [], [], [], []

    for class_id in range(3):
        rows = data[data["Species"] == class_names[class_id]]
        x = rows[feature_names].values.astype(float)
        for i in range(len(x)):
            if i < 30:
                train_x.append(x[i])
                train_y.append(class_id)
            else:
                test_x.append(x[i])
                test_y.append(class_id)

    train_x = np.array(train_x)
    test_x = np.array(test_x)
    train_y = np.array(train_y)
    test_y = np.array(test_y)

    min_values = train_x.min(axis=0)
    max_values = train_x.max(axis=0)
    train_x = (train_x - min_values) / (max_values - min_values)
    test_x = (test_x - min_values) / (max_values - min_values)

    return train_x, train_y, test_x, test_y

def activation(v, activation_name):
    if activation_name == "sigmoid":
        return 1 / (1 + np.exp(-v))
    else:
        return np.tanh(v)

def derivative(y, activation_name):
    if activation_name == "sigmoid":
        return y * (1 - y)
    else:
        return 1 - y * y

def forward(x, weights, biases, activation_name):
    outputs = [x]
    num_layers = len(weights)
    for i in range(num_layers):
        v = np.dot(weights[i], outputs[i]) + biases[i]
        y = activation(v, activation_name)
        outputs.append(y)
    return outputs

def train_model(train_x, train_y, hidden_sizes, eta, epochs, use_bias, activation_name):
    layer_sizes = [5] + hidden_sizes + [3]
    num_layers = len(layer_sizes) - 1

    weights = []
    biases = []
    for i in range(num_layers):
        w = np.random.uniform(-0.5, 0.5, (layer_sizes[i + 1], layer_sizes[i]))
        weights.append(w)
        if use_bias:
            b = np.random.uniform(-0.5, 0.5, layer_sizes[i + 1])
        else:
            b = np.zeros(layer_sizes[i + 1])
        biases.append(b)

    for epoch in range(epochs):
        order = np.random.permutation(len(train_x))
        for k in order:
            x = train_x[k]
            if activation_name == "sigmoid":
                d = np.zeros(3)
            else:
                d = -np.ones(3)
            d[train_y[k]] = 1

            outputs = forward(x, weights, biases, activation_name)

            deltas = [None] * num_layers
            error = d - outputs[num_layers]
            deltas[num_layers - 1] = error * derivative(outputs[num_layers], activation_name)

            for i in range(num_layers - 2, -1, -1):
                error = np.dot(weights[i + 1].T, deltas[i + 1])
                deltas[i] = error * derivative(outputs[i + 1], activation_name)

            for i in range(num_layers):
                weights[i] += eta * np.outer(deltas[i], outputs[i])
                if use_bias:
                    biases[i] += eta * deltas[i]

    return weights, biases

def predict(x, weights, biases, activation_name):
    outputs = forward(x, weights, biases, activation_name)
    last = outputs[len(weights)]
    return int(np.argmax(last))

def compute_confusion_matrix(x_data, y_data, weights, biases, activation_name):
    matrix = np.zeros((3, 3), dtype=int)
    for i in range(len(x_data)):
        predicted = predict(x_data[i], weights, biases, activation_name)
        matrix[y_data[i]][predicted] += 1
    accuracy = np.trace(matrix) / len(x_data) * 100
    return matrix, accuracy

def predict_single_sample(sample_list, weights, biases, activation_name):
    global min_values, max_values
    sample = np.array(sample_list)
    sample = (sample - min_values) / (max_values - min_values)
    pred_idx = predict(sample, weights, biases, activation_name)
    return class_names[pred_idx]