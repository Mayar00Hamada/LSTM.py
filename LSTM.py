import numpy as np

# ---------- Activation Functions ----------
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

# ---------- Input sequence ----------
# Example: 1,2,3 -> predict next value
inputs = [1, 2, 3]

# ---------- LSTM Dimensions ----------
input_dim = 1
hidden_dim = 1

# ---------- Initialize Weights ----------
np.random.seed(1)

Wf = np.random.randn(hidden_dim, input_dim)
Wi = np.random.randn(hidden_dim, input_dim)
Wo = np.random.randn(hidden_dim, input_dim)
Wc = np.random.randn(hidden_dim, input_dim)

Uf = np.random.randn(hidden_dim, hidden_dim)
Ui = np.random.randn(hidden_dim, hidden_dim)
Uo = np.random.randn(hidden_dim, hidden_dim)
Uc = np.random.randn(hidden_dim, hidden_dim)

bf = np.zeros((hidden_dim, 1))
bi = np.zeros((hidden_dim, 1))
bo = np.zeros((hidden_dim, 1))
bc = np.zeros((hidden_dim, 1))

# ---------- Initial States ----------
h = np.zeros((hidden_dim, 1))
c = np.zeros((hidden_dim, 1))

# ---------- LSTM Forward Pass ----------
for t, x in enumerate(inputs):

    x = np.array([[x]])

    # Forget Gate
    f = sigmoid(Wf @ x + Uf @ h + bf)

    # Input Gate
    i = sigmoid(Wi @ x + Ui @ h + bi)

    # Candidate Cell
    c_tilde = tanh(Wc @ x + Uc @ h + bc)

    # Cell State Update
    c = f * c + i * c_tilde

    # Output Gate
    o = sigmoid(Wo @ x + Uo @ h + bo)

    # Hidden State
    h = o * tanh(c)

    print(f"\nTime step {t+1}")
    print("Forget gate:", f)
    print("Input gate:", i)
    print("Candidate:", c_tilde)
    print("Cell state:", c)
    print("Output gate:", o)
    print("Hidden state:", h)

# ---------- Output Layer (Prediction) ----------
Wy = np.array([[1.2]])
by = np.array([[0.5]])

y_pred = Wy @ h + by

print("\nPredicted next value:", y_pred[0][0])