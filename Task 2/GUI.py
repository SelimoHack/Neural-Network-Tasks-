import tkinter as tk
from tkinter import ttk, messagebox
import task2

class MLPApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Penguins MLP Classifier")
        self.root.geometry("600x650")

        self.weights = None
        self.biases = None
        self.activation_name = "sigmoid"

        # Load dataset
        self.train_x, self.train_y, self.test_x, self.test_y = task2.load_and_preprocess_data()

        # Input Frame
        frame = ttk.LabelFrame(root, text="Model Hyperparameters")
        frame.pack(fill="x", padx=10, pady=5)

        ttk.Label(frame, text="Hidden Layer Neurons (comma-separated, e.g. 10,5):").grid(row=0, column=0, sticky="w", padx=5, pady=5)
        self.entry_hidden = ttk.Entry(frame)
        self.entry_hidden.insert(0, "8")
        self.entry_hidden.grid(row=0, column=1, padx=5, pady=5)

        ttk.Label(frame, text="Learning Rate (eta):").grid(row=1, column=0, sticky="w", padx=5, pady=5)
        self.entry_eta = ttk.Entry(frame)
        self.entry_eta.insert(0, "0.1")
        self.entry_eta.grid(row=1, column=1, padx=5, pady=5)

        ttk.Label(frame, text="Epochs:").grid(row=2, column=0, sticky="w", padx=5, pady=5)
        self.entry_epochs = ttk.Entry(frame)
        self.entry_epochs.insert(0, "100")
        self.entry_epochs.grid(row=2, column=1, padx=5, pady=5)

        self.var_bias = tk.BooleanVar(value=True)
        ttk.Checkbutton(frame, text="Include Bias", variable=self.var_bias).grid(row=3, column=0, sticky="w", padx=5, pady=5)

        ttk.Label(frame, text="Activation Function:").grid(row=4, column=0, sticky="w", padx=5, pady=5)
        self.combo_act = ttk.Combobox(frame, values=["sigmoid", "tanh"], state="readonly")
        self.combo_act.set("sigmoid")
        self.combo_act.grid(row=4, column=1, padx=5, pady=5)

        ttk.Button(frame, text="Train Network", command=self.train_network).grid(row=5, column=0, columnspan=2, pady=10)

        # Results Display
        results_frame = ttk.LabelFrame(root, text="Training Results")
        results_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self.txt_results = tk.Text(results_frame, height=12)
        self.txt_results.pack(fill="both", expand=True, padx=5, pady=5)

        # Single Sample Frame
        sample_frame = ttk.LabelFrame(root, text="Classify Single Sample")
        sample_frame.pack(fill="x", padx=10, pady=5)

        ttk.Label(sample_frame, text="Culmen Length:").grid(row=0, column=0, padx=2, pady=2)
        self.ent_cl = ttk.Entry(sample_frame, width=8)
        self.ent_cl.grid(row=0, column=1, padx=2, pady=2)

        ttk.Label(sample_frame, text="Culmen Depth:").grid(row=0, column=2, padx=2, pady=2)
        self.ent_cd = ttk.Entry(sample_frame, width=8)
        self.ent_cd.grid(row=0, column=3, padx=2, pady=2)

        ttk.Label(sample_frame, text="Flipper Length:").grid(row=1, column=0, padx=2, pady=2)
        self.ent_fl = ttk.Entry(sample_frame, width=8)
        self.ent_fl.grid(row=1, column=1, padx=2, pady=2)

        ttk.Label(sample_frame, text="Origin Location:").grid(row=1, column=2, padx=2, pady=2)
        self.combo_origin = ttk.Combobox(sample_frame, values=["Torgersen", "Biscoe", "Dream"], state="readonly", width=10)
        self.combo_origin.set("Torgersen")
        self.combo_origin.grid(row=1, column=3, padx=2, pady=2)

        ttk.Label(sample_frame, text="Body Mass:").grid(row=2, column=0, padx=2, pady=2)
        self.ent_bm = ttk.Entry(sample_frame, width=8)
        self.ent_bm.grid(row=2, column=1, padx=2, pady=2)

        ttk.Button(sample_frame, text="Predict Class", command=self.predict_sample).grid(row=2, column=2, columnspan=2, pady=5)

    def train_network(self):
        try:
            hidden_sizes = [int(x.strip()) for x in self.entry_hidden.get().split(",")]
            eta = float(self.entry_eta.get())
            epochs = int(self.entry_epochs.get())
            use_bias = self.var_bias.get()
            self.activation_name = self.combo_act.get()

            self.weights, self.biases = task2.train_model(
                self.train_x, self.train_y, hidden_sizes, eta, epochs, use_bias, self.activation_name
            )

            train_mat, train_acc = task2.compute_confusion_matrix(self.train_x, self.train_y, self.weights, self.biases, self.activation_name)
            test_mat, test_acc = task2.compute_confusion_matrix(self.test_x, self.test_y, self.weights, self.biases, self.activation_name)

            self.txt_results.delete(1.0, tk.END)
            self.txt_results.insert(tk.END, f"=== Training Completed ===\n")
            self.txt_results.insert(tk.END, f"Train Accuracy: {train_acc:.2f}%\n")
            self.txt_results.insert(tk.END, f"Train Confusion Matrix:\n{train_mat}\n\n")
            self.txt_results.insert(tk.END, f"Test Accuracy: {test_acc:.2f}%\n")
            self.txt_results.insert(tk.END, f"Test Confusion Matrix:\n{test_mat}\n")

        except Exception as e:
            messagebox.showerror("Error", f"Failed to train network: {str(e)}")

    def predict_sample(self):
        if self.weights is None:
            messagebox.showwarning("Warning", "Please train the model first!")
            return
        try:
            sample = [
                float(self.ent_cl.get()),
                float(self.ent_cd.get()),
                float(self.ent_fl.get()),
                task2.origin_map[self.combo_origin.get()],
                float(self.ent_bm.get())
            ]
            pred_class = task2.predict_single_sample(sample, self.weights, self.biases, self.activation_name)
            messagebox.showinfo("Prediction Result", f"Predicted Species: {pred_class}")
        except Exception as e:
            messagebox.showerror("Error", f"Invalid sample input: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = MLPApp(root)
    root.mainloop()