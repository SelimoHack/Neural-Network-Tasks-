from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


DATA_PATH = Path(__file__).with_name("penguins.csv")
FEATURES = [
    "CulmenLength",
    "CulmenDepth",
    "FlipperLength",
    "OriginLocation",
    "BodyMass",
]
CLASSES = ["Adelie", "Chinstrap", "Gentoo"]
ORIGIN_MAP = {"Biscoe": 0.0, "Dream": 1.0, "Torgersen": 2.0}


def load_dataset(path=DATA_PATH):
    data = pd.read_csv(path)
    data["OriginLocation"] = data["OriginLocation"].map(ORIGIN_MAP)

    numeric_features = [
        "CulmenLength",
        "CulmenDepth",
        "FlipperLength",
        "BodyMass",
    ]

    for feature in numeric_features:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")
        data[feature] = data.groupby("Species")[feature].transform(
            lambda values: values.fillna(values.median())
        )
        data[feature] = data[feature].fillna(data[feature].median())

    data["OriginLocation"] = data["OriginLocation"].fillna(
        data["OriginLocation"].median()
    )
    return data


def split_two_classes(data, class1, class2, features, seed=42):
    subset = data[data["Species"].isin([class1, class2])]
    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    for current_class in (class1, class2):
        indices = np.array(
            subset.index[subset["Species"] == current_class].to_numpy(),
            copy=True,
        )
        rng.shuffle(indices)
        train_indices.extend(indices[:30])
        test_indices.extend(indices[30:50])

    train = data.loc[train_indices]
    test = data.loc[test_indices]
    x_train_raw = train[features].to_numpy(dtype=float)
    x_test_raw = test[features].to_numpy(dtype=float)
    mean = x_train_raw.mean(axis=0)
    std = x_train_raw.std(axis=0)
    std[std == 0] = 1.0

    x_train = (x_train_raw - mean) / std
    x_test = (x_test_raw - mean) / std
    y_train = np.where(train["Species"].to_numpy() == class1, -1.0, 1.0)
    y_test = np.where(test["Species"].to_numpy() == class1, -1.0, 1.0)

    return x_train, y_train, x_test, y_test, mean, std


class Perceptron:
    def __init__(self, learning_rate=0.01, epochs=100, use_bias=True, seed=42):
        self.lr = float(learning_rate)
        self.epochs = int(epochs)
        self.use_bias = bool(use_bias)
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, 2)
        self.b = float(rng.normal(0, 0.01)) if self.use_bias else 0.0

    def predict(self, x):
        return np.where(x @ self.w + self.b >= 0, 1.0, -1.0)

    def fit(self, x, y, threshold=0.0):
        for _ in range(self.epochs):
            errors = 0
            for sample, target in zip(x, y):
                prediction = 1.0 if sample @ self.w + self.b >= 0 else -1.0
                error = target - prediction
                if error != 0:
                    self.w += self.lr * error * sample
                    if self.use_bias:
                        self.b += self.lr * error
                    errors += 1
            if errors == 0:
                break
        return self


class Adaline:
    def __init__(self, learning_rate=0.01, epochs=100, use_bias=True, seed=42):
        self.lr = float(learning_rate)
        self.epochs = int(epochs)
        self.use_bias = bool(use_bias)
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.01, 2)
        self.b = float(rng.normal(0, 0.01)) if self.use_bias else 0.0

    def predict(self, x):
        return np.where(x @ self.w + self.b >= 0, 1.0, -1.0)

    def fit(self, x, y, threshold=0.001):
        for _ in range(self.epochs):
            for sample, target in zip(x, y):
                output = sample @ self.w + self.b
                error = target - output
                self.w += self.lr * error * sample
                if self.use_bias:
                    self.b += self.lr * error

            mse = np.mean((y - (x @ self.w + self.b)) ** 2)
            if mse <= float(threshold):
                break
        return self


def confusion_matrix_manual(y_true, y_pred):
    matrix = np.zeros((2, 2), dtype=int)
    for true, predicted in zip(y_true, y_pred):
        row = 0 if true == -1 else 1
        column = 0 if predicted == -1 else 1
        matrix[row, column] += 1
    return matrix


def evaluate(y_true, y_pred):
    matrix = confusion_matrix_manual(y_true, y_pred)
    accuracy = np.mean(y_true == y_pred) * 100
    return matrix, float(accuracy)


def format_results(result):
    matrix = result["matrix"]
    class1 = result["class1"]
    class2 = result["class2"]
    weights = result["model"].w

    return (
        "EXPERIMENT RESULTS\n"
        "────────────────────────\n"
        f"Algorithm       {result['algorithm']}\n"
        f"Features        {result['features'][0]}, {result['features'][1]}\n"
        f"Classes         {class1} (-1), {class2} (+1)\n"
        f"Training        {result['train_count']} samples\n"
        f"Testing         {result['test_count']} samples\n\n"
        f"Accuracy        {result['accuracy']:.2f}%\n"
        f"Weight 1        {weights[0]: .6f}\n"
        f"Weight 2        {weights[1]: .6f}\n"
        f"Bias             {result['model'].b: .6f}\n\n"
        "CONFUSION MATRIX\n"
        "────────────────────────\n"
        f"{'Actual / Pred.':<18}{class1:>10}{class2:>12}\n"
        f"{class1:<18}{matrix[0, 0]:>10}{matrix[0, 1]:>12}\n"
        f"{class2:<18}{matrix[1, 0]:>10}{matrix[1, 1]:>12}"
    )


def create_figure(x_train, y_train, model, features, class1, class2, result):
    figure = plt.Figure(figsize=(12, 6), dpi=100)
    plot_axis = figure.add_subplot(1, 2, 1)
    result_axis = figure.add_subplot(1, 2, 2)

    colors = {-1.0: "tab:blue", 1.0: "tab:orange"}
    for label, name in ((-1.0, class1), (1.0, class2)):
        mask = y_train == label
        plot_axis.scatter(
            x_train[mask, 0],
            x_train[mask, 1],
            label=name,
            alpha=0.8,
            edgecolor="black",
            color=colors[label],
        )

    x_min = x_train[:, 0].min() - 0.5
    x_max = x_train[:, 0].max() + 0.5
    x_values = np.linspace(x_min, x_max, 200)

    if abs(model.w[1]) > 1e-10:
        y_values = -(model.w[0] * x_values + model.b) / model.w[1]
        plot_axis.plot(x_values, y_values, color="black", linewidth=2, label="Decision boundary")
    elif abs(model.w[0]) > 1e-10:
        boundary = -model.b / model.w[0]
        plot_axis.axvline(boundary, color="black", linewidth=2, label="Decision boundary")

    plot_axis.set_xlabel(f"{features[0]} (standardized)")
    plot_axis.set_ylabel(f"{features[1]} (standardized)")
    plot_axis.set_title(f"{result['algorithm']}: {class1} vs {class2}")
    plot_axis.grid(alpha=0.25)
    plot_axis.legend()

    result_axis.axis("off")
    result_axis.text(
        0.02,
        0.98,
        format_results(result),
        transform=result_axis.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f4f6f8", "edgecolor": "#9aa4ad"},
    )

    figure.tight_layout(pad=2.0)
    return figure


def run_experiment(data, features, class1, class2, algorithm, learning_rate, epochs, threshold, use_bias):
    x_train, y_train, x_test, y_test, mean, std = split_two_classes(
        data, class1, class2, features
    )
    model_class = Perceptron if algorithm == "Perceptron" else Adaline
    model = model_class(learning_rate, epochs, use_bias)
    model.fit(x_train, y_train, threshold)
    predictions = model.predict(x_test)
    matrix, accuracy = evaluate(y_test, predictions)

    return {
        "model": model,
        "matrix": matrix,
        "accuracy": accuracy,
        "features": features,
        "class1": class1,
        "class2": class2,
        "algorithm": algorithm,
        "train_count": len(x_train),
        "test_count": len(x_test),
        "mean": mean,
        "std": std,
        "x_train": x_train,
        "y_train": y_train,
    }


class PenguinsGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Neural Networks Lab 3 - Task 1")
        self.root.geometry("1450x850")
        self.root.minsize(1150, 700)
        self.data = load_dataset()
        self.feature1 = tk.StringVar(value="CulmenLength")
        self.feature2 = tk.StringVar(value="CulmenDepth")
        self.class1 = tk.StringVar(value="Adelie")
        self.class2 = tk.StringVar(value="Gentoo")
        self.algorithm = tk.StringVar(value="Perceptron")
        self.learning_rate = tk.StringVar(value="0.01")
        self.epochs = tk.StringVar(value="100")
        self.threshold = tk.StringVar(value="0.001")
        self.use_bias = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Dataset loaded: 150 rows retained.")
        self.canvas = None
        self.build_ui()

    def build_ui(self):
        frame = ttk.Frame(self.root, padding=18)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Penguins Binary Classifier", font=("Arial", 18, "bold")).grid(
            row=0, column=0, columnspan=4, sticky="w", pady=(0, 14)
        )

        controls = [
            ("Feature 1", self.feature1, FEATURES),
            ("Feature 2", self.feature2, FEATURES),
            ("Class 1", self.class1, CLASSES),
            ("Class 2", self.class2, CLASSES),
        ]
        for index, (label, variable, values) in enumerate(controls):
            row = index // 2 + 1
            column = (index % 2) * 2
            ttk.Label(frame, text=label).grid(row=row, column=column, sticky="w")
            ttk.Combobox(
                frame,
                textvariable=variable,
                values=values,
                state="readonly",
                width=22,
            ).grid(row=row, column=column + 1, sticky="w", padx=6, pady=5)

        ttk.Label(frame, text="Learning rate (eta)").grid(row=3, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.learning_rate, width=25).grid(
            row=3, column=1, sticky="w", padx=6, pady=5
        )
        ttk.Label(frame, text="Epochs").grid(row=3, column=2, sticky="w")
        ttk.Entry(frame, textvariable=self.epochs, width=25).grid(
            row=3, column=3, sticky="w", padx=6, pady=5
        )

        ttk.Label(frame, text="MSE threshold (Adaline)").grid(row=4, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.threshold, width=25).grid(
            row=4, column=1, sticky="w", padx=6, pady=5
        )
        ttk.Checkbutton(frame, text="Use bias", variable=self.use_bias).grid(
            row=4, column=2, columnspan=2, sticky="w", padx=6, pady=5
        )

        ttk.Label(frame, text="Algorithm").grid(row=5, column=0, sticky="w")
        ttk.Radiobutton(frame, text="Perceptron", variable=self.algorithm, value="Perceptron").grid(
            row=5, column=1, sticky="w"
        )
        ttk.Radiobutton(frame, text="Adaline", variable=self.algorithm, value="Adaline").grid(
            row=5, column=2, sticky="w"
        )
        ttk.Button(frame, text="Train, Test and Plot", command=self.run).grid(
            row=6, column=0, columnspan=4, sticky="ew", pady=14
        )
        ttk.Label(frame, textvariable=self.status, foreground="blue").grid(
            row=7, column=0, columnspan=4, sticky="w", pady=5
        )

        self.plot_frame = ttk.LabelFrame(frame, text="Decision boundary and results", padding=4)
        self.plot_frame.grid(row=8, column=0, columnspan=4, sticky="nsew", pady=8)

        for column in (1, 3):
            frame.columnconfigure(column, weight=1)
        frame.rowconfigure(8, weight=1)

    def run(self):
        try:
            feature1 = self.feature1.get()
            feature2 = self.feature2.get()
            class1 = self.class1.get()
            class2 = self.class2.get()
            learning_rate = float(self.learning_rate.get())
            epochs = int(self.epochs.get())
            threshold = float(self.threshold.get())

            if feature1 == feature2:
                raise ValueError("Choose two different features.")
            if class1 == class2:
                raise ValueError("Choose two different classes.")
            if learning_rate <= 0 or epochs <= 0 or threshold < 0:
                raise ValueError("Learning rate and epochs must be positive; threshold cannot be negative.")

            result = run_experiment(
                self.data,
                [feature1, feature2],
                class1,
                class2,
                self.algorithm.get(),
                learning_rate,
                epochs,
                threshold,
                self.use_bias.get(),
            )
            figure = create_figure(
                result["x_train"],
                result["y_train"],
                result["model"],
                result["features"],
                class1,
                class2,
                result,
            )

            if self.canvas is not None:
                self.canvas.get_tk_widget().destroy()
                plt.close(self.canvas.figure)

            self.canvas = FigureCanvasTkAgg(figure, master=self.plot_frame)
            self.canvas.draw()
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            self.status.set("Training and testing complete. Results are shown beside the plot.")
        except Exception as error:
            messagebox.showerror("Input error", str(error))


if __name__ == "__main__":
    application = tk.Tk()
    PenguinsGUI(application)
    application.mainloop()
