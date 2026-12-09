# Neural Network Tasks

Coursework for the **Neural Networks** course — Faculty of Computer and Information Sciences, Ain Shams University (Scientific Computing department).

Both tasks classify penguin species from the **Penguins** dataset, implemented from scratch with NumPy (no ML libraries), each with a Tkinter GUI.

## Dataset

`penguins.csv` — 150 rows, 3 species (**Adelie**, **Chinstrap**, **Gentoo**), 50 samples each.

| Feature | Description |
|---|---|
| `CulmenLength` | Bill length (mm) |
| `CulmenDepth` | Bill depth (mm) |
| `FlipperLength` | Flipper length (mm) |
| `OriginLocation` | Island: Biscoe / Dream / Torgersen (encoded numerically) |
| `BodyMass` | Body mass (g) |

## Repository Structure

```
.
├── Task1/
│   └── Task1_Penguins_Solution/
│       ├── main.py              # Perceptron + Adaline implementation and GUI
│       ├── penguins.csv         # Dataset
│       ├── results.csv          # Log of all experiments (settings, accuracy, confusion matrix, weights)
│       ├── analysis_report.docx # Written analysis of the experiments
│       └── plots/               # Decision-boundary plots (5 per algorithm)
└── Task 2/
    ├── task2.py                 # Back-propagation MLP (preprocessing, training, evaluation)
    ├── GUI.py                   # Tkinter GUI for training and single-sample prediction
    ├── penguins.csv             # Dataset
    └── Task 2 Report Back-Propagation Neural Network.docx  # Written report
```

## Task 1 — Perceptron & Adaline (Binary Classification)

Classifies two chosen species using two chosen features.

- **Algorithms:** Perceptron (error-driven updates) and Adaline (LMS / delta rule with an MSE stopping threshold), both written from scratch.
- **Split:** 30 training / 20 testing samples per class (60 train / 40 test), shuffled with a fixed seed.
- **Preprocessing:** missing values filled with the per-species median; features standardized using training-set statistics.
- **Configurable in the GUI:** feature pair, class pair, learning rate (η), epochs, MSE threshold, bias on/off, algorithm.
- **Output:** accuracy, confusion matrix, learned weights/bias, and the decision boundary plotted over the training data.
- **Experiments:** five runs per algorithm covering easy and hard class/feature combinations are logged in `results.csv`, plotted in `plots/`, and discussed in `analysis_report.docx`.

### Run

```bash
cd Task1/Task1_Penguins_Solution
python main.py
```

## Task 2 — Multi-Layer Perceptron with Back-Propagation (3-Class Classification)

A fully connected neural network trained with back-propagation to classify all three species.

- **Architecture:** 5 inputs → user-defined hidden layers (e.g. `10,5`) → 3 outputs.
- **Activations:** sigmoid or tanh (selectable).
- **Training:** online (per-sample) back-propagation with shuffled samples each epoch; optional bias.
- **Split:** first 30 samples of each class for training, remaining 20 for testing; rows with missing values and duplicates are dropped.
- **Preprocessing:** min-max normalization using training-set min/max.
- **Output:** train and test accuracy with confusion matrices, plus a single-sample prediction panel in the GUI.

### Run

```bash
cd "Task 2"
python GUI.py
```

## Requirements

- Python 3.8+
- `numpy`, `pandas`, `matplotlib`
- `tkinter` (bundled with most Python installs; on Debian/Ubuntu: `sudo apt install python3-tk`)

```bash
pip install numpy pandas matplotlib
```

## Author

**Ahmed** ([@SelimoHack](https://github.com/SelimoHack)) — Faculty of Computer and Information Sciences, Ain Shams University
