import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================
# GENERATE 1000 INPUT VALUES
# =========================================

x = np.linspace(-10, 10, 1000)

# =========================================
# ACTIVATION FUNCTIONS
# =========================================

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def elu(x, alpha=1):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))

def prelu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def selu(x, lambda_=1.0507, alpha=1.6733):
    return lambda_ * np.where(x > 0, x, alpha * (np.exp(x) - 1))

def softsign(x):
    return x / (1 + np.abs(x))

def softplus(x):
    return np.log(1 + np.exp(x))

def hard_sigmoid(x):
    return np.clip(0.2 * x + 0.5, 0, 1)

def swish(x):
    return x * sigmoid(x)

def mish(x):
    return x * np.tanh(np.log(1 + np.exp(x)))

# =========================================
# YOUR CUSTOM FUNCTION (AHF)
# =========================================

def ahf(x, alpha=0.5, beta=0.1):
    sig = 1 / (1 + np.exp(-beta * x))
    return np.tanh(x) * (1 + alpha * sig)

# =========================================
# COMPUTE OUTPUTS
# =========================================

data = pd.DataFrame({
    'Input': x,
    'Sigmoid': sigmoid(x),
    'Tanh': tanh(x),
    'ReLU': relu(x),
    'ELU': elu(x),
    'PReLU': prelu(x),
    'Leaky_ReLU': leaky_relu(x),
    'SELU': selu(x),
    'Softsign': softsign(x),
    'Softplus': softplus(x),
    'Hard_Sigmoid': hard_sigmoid(x),
    'Swish': swish(x),
    'Mish': mish(x),
    'AHF': ahf(x)
})

# =========================================
# SAVE TO EXCEL
# =========================================

data.to_excel("activation_functions_output.xlsx", index=False)

print("Excel file created successfully!")

# =========================================
# INDIVIDUAL FUNCTION GRAPHS
# =========================================

functions = [
    'Sigmoid', 'Tanh', 'ReLU', 'ELU',
    'PReLU', 'Leaky_ReLU', 'SELU',
    'Softsign', 'Softplus', 'Hard_Sigmoid',
    'Swish', 'Mish', 'AHF'
]

for func in functions:

    plt.figure(figsize=(8,5))

    plt.plot(x, data[func])

    plt.title(f"{func} Activation Function")

    plt.xlabel("Input")

    plt.ylabel("Output")

    plt.grid(True)

    plt.savefig(f"{func}.png")

    plt.show()


# =========================================
# STATISTICAL SUMMARY
# =========================================

summary = pd.DataFrame({
    "Function": functions,
    "Min_Output": [data[f].min() for f in functions],
    "Max_Output": [data[f].max() for f in functions],
    "Mean_Output": [data[f].mean() for f in functions],
    "Std_Deviation": [data[f].std() for f in functions]
})

summary.to_excel("activation_summary.xlsx", index=False)

print(summary)

# =========================================
# COMPARISON GRAPH
# =========================================

plt.figure(figsize=(16,10))

for func in functions:
    plt.plot(x, data[func], label=func)

plt.title("Activation Function Comparison")

plt.xlabel("Input")

plt.ylabel("Output")

plt.legend()

plt.grid(True)

plt.savefig("Activation_Function_Comparison.png")

plt.show()