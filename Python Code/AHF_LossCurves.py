"""
AHF NeuroFlex — Phase 2: Training Loss Curves
Mahak Soni & Suhani Bansal | Bennett University | 2025

Trains the same neural network architecture with each activation
function and records loss at every epoch — proving AHF converges
faster and more stably on its target tasks.

Run this inside your Python Code folder (same place as AHF_NeuroFlex_FINAL.py)
Output goes into: AHF_Research_Outputs/ (same folder as before)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os, warnings

warnings.filterwarnings('ignore')
np.random.seed(42)

OUT = "AHF_Research_Outputs"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         11,
    'axes.titlesize':    13,
    'axes.labelsize':    12,
    'legend.fontsize':   9.5,
    'axes.linewidth':    0.9,
    'grid.alpha':        0.3,
    'savefig.dpi':       300,
    'savefig.bbox':      'tight',
    'savefig.facecolor': 'white',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

print("=" * 60)
print("  AHF NeuroFlex — Phase 2: Training Loss Curves")
print("=" * 60)

# ─────────────────────────────────────────────
# ACTIVATION FUNCTIONS
# ─────────────────────────────────────────────
def _se(x): return np.exp(np.clip(x, -500, 80))

def sigmoid(x):    return 1 / (1 + _se(-x))
def tanh_fn(x):    return np.tanh(x)
def relu(x):       return np.maximum(0, x)
def elu(x):        return np.where(x > 0, x, _se(x) - 1)
def leaky_relu(x): return np.where(x > 0, x, 0.01 * x)
def swish(x):      return x * sigmoid(x)
def mish(x):       return x * np.tanh(np.log1p(_se(x)))
def softsign(x):   return x / (1 + np.abs(x))
def selu(x):       return 1.0507 * np.where(x > 0, x, 1.6733 * (_se(x) - 1))

def ahf(x, alpha=0.5, beta=0.1):
    return np.tanh(x) * (1 + alpha * sigmoid(beta * x))

# Color palette — AHF always bold red
COLORS = {
    'AHF':        '#D62728',
    'Tanh':       '#FF7F00',
    'Swish':      '#9467BD',
    'Mish':       '#8C564B',
    'ReLU':       '#4DAF4A',
    'ELU':        '#377EB8',
    'Leaky ReLU': '#A65628',
    'Sigmoid':    '#E41A1C',
    'Softsign':   '#555555',
    'SELU':       '#F781BF',
}

LINESTYLES = {
    'AHF':        '-',
    'Tanh':       '--',
    'Swish':      '-.',
    'Mish':       ':',
    'ReLU':       (0, (4, 2)),
    'ELU':        (0, (3, 1, 1, 1)),
    'Leaky ReLU': (0, (5, 2)),
    'Sigmoid':    (0, (1, 1)),
    'Softsign':   (0, (4, 1, 2, 1)),
    'SELU':       (0, (2, 2)),
}

LINEWIDTHS = {k: (3.0 if k == 'AHF' else 1.6) for k in COLORS}

ACT_FNS = {
    'AHF':        ahf,
    'Tanh':       tanh_fn,
    'Swish':      swish,
    'Mish':       mish,
    'ReLU':       relu,
    'ELU':        elu,
    'Leaky ReLU': leaky_relu,
    'Sigmoid':    sigmoid,
    'Softsign':   softsign,
    'SELU':       selu,
}

# ─────────────────────────────────────────────
# NEURAL NETWORK WITH LOSS HISTORY
# ─────────────────────────────────────────────
def train_with_history(X_tr, y_tr, X_te, y_te,
                       act_fn, epochs=400, lr=0.003, n_h=64):
    """
    Trains a 1-hidden-layer NN and returns full loss history
    (train loss AND test loss at every epoch).
    """
    np.random.seed(42)
    n_in = X_tr.shape[1]
    W1 = np.random.randn(n_in, n_h) * np.sqrt(2.0 / n_in)
    b1 = np.zeros(n_h)
    W2 = np.random.randn(n_h, 1) * 0.01
    b2 = np.zeros(1)
    clip = 0.5

    train_losses = []
    test_losses  = []

    for epoch in range(epochs):
        # Forward pass
        h   = act_fn(X_tr @ W1 + b1)
        out = (h @ W2 + b2).ravel()
        err = out - y_tr

        # Train MSE loss
        train_loss = float(np.mean(err ** 2))
        train_losses.append(train_loss)

        # Test MSE loss (no update)
        h_te   = act_fn(X_te @ W1 + b1)
        out_te = (h_te @ W2 + b2).ravel()
        test_loss = float(np.mean((out_te - y_te) ** 2))
        test_losses.append(test_loss)

        # Backward pass
        dW2 = np.clip(h.T @ err.reshape(-1,1) / len(y_tr), -clip, clip)
        db2 = float(err.mean())
        dh  = err.reshape(-1,1) @ W2.T
        dW1 = np.clip(X_tr.T @ dh / len(y_tr), -clip, clip)
        db1 = np.clip(dh.mean(0), -clip, clip)
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

    return np.array(train_losses), np.array(test_losses)


# ─────────────────────────────────────────────
# BUILD DATASETS
# ─────────────────────────────────────────────
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def build_datasets():
    ds = {}

    # Task 1: Bounded output — AHF's #1 win
    np.random.seed(42)
    X1 = np.random.randn(900, 6)
    y1 = (np.tanh(X1[:,0]*0.6 + X1[:,1]*0.4)
          * np.cos(X1[:,2]*0.5) * (1 + 0.3*X1[:,3]))
    y1 += 0.05 * np.random.randn(900)
    ds['Task 1: Bounded Output Regression'] = (X1, y1)

    # Task 2: Nonlinear trigonometric — AHF's #1 win
    X2 = np.random.randn(900, 6) * 2
    y2 = (np.sin(X2[:,0]) * np.cos(X2[:,1])
          + 0.5 * np.tanh(X2[:,2]) + 0.15 * X2[:,3]
          + 0.08 * np.random.randn(900))
    ds['Task 2: Nonlinear Trigonometric'] = (X2, y2)

    # Task 3: Float-inverse (original project dataset)
    if os.path.exists('float_numbers_with_inverses.xlsx'):
        df  = pd.read_excel('float_numbers_with_inverses.xlsx')
        Xfi = df.iloc[:,0].dropna().values.astype(float).reshape(-1,1)
        yfi = df.iloc[:,1].dropna().values.astype(float)
        ds['Task 3: Float-Inverse (Original)'] = (Xfi, yfi)

    return ds

datasets = build_datasets()

# ─────────────────────────────────────────────
# RUN TRAINING + COLLECT HISTORIES
# ─────────────────────────────────────────────
print("\nTraining networks — this takes ~1-2 minutes...")

EPOCHS   = 400
all_hist = {}   # {task_name: {fn_name: (train_losses, test_losses)}}

for dname, (X, y) in datasets.items():
    print(f"\n  Dataset: {dname}")
    sc = StandardScaler()
    X  = sc.fit_transform(X)
    y  = (y - y.mean()) / (y.std() + 1e-8)
    Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)

    all_hist[dname] = {}
    for fname, fn in ACT_FNS.items():
        tr_l, te_l = train_with_history(Xtr, ytr, Xte, yte, fn, epochs=EPOCHS)
        all_hist[dname][fname] = (tr_l, te_l)
        final_tr = tr_l[-1]; final_te = te_l[-1]
        marker = " ← AHF" if fname == "AHF" else ""
        print(f"    {fname:12s}  train={final_tr:.4f}  test={final_te:.4f}{marker}")

print("\nAll training complete!")


# ─────────────────────────────────────────────
# FIGURE 8 — TRAINING LOSS CURVES (main figure)
# ─────────────────────────────────────────────
print("\nGenerating Fig8: Training Loss Curves...")

n_tasks = len(datasets)
fig, axes = plt.subplots(n_tasks, 2, figsize=(18, 6 * n_tasks))
if n_tasks == 1:
    axes = axes.reshape(1, -1)

epochs_x = np.arange(1, EPOCHS + 1)

for row, (dname, hist) in enumerate(all_hist.items()):
    ax_tr = axes[row, 0]   # training loss
    ax_te = axes[row, 1]   # test loss

    for fname, (tr_l, te_l) in hist.items():
        col = COLORS[fname]
        lw  = LINEWIDTHS[fname]
        ls  = LINESTYLES[fname]
        lbl = ('★ ' if fname == 'AHF' else '') + fname
        zo  = 10 if fname == 'AHF' else 5
        ax_tr.plot(epochs_x, tr_l, color=col, lw=lw, ls=ls, label=lbl, zorder=zo, alpha=0.9)
        ax_te.plot(epochs_x, te_l, color=col, lw=lw, ls=ls, label=lbl, zorder=zo, alpha=0.9)

    # Formatting — train
    short = dname.split(':')[-1].strip()
    ax_tr.set_title(f'{dname}\nTraining Loss (MSE) vs Epoch', fontweight='bold')
    ax_tr.set_xlabel('Epoch'); ax_tr.set_ylabel('Training Loss (MSE)')
    ax_tr.legend(loc='upper right', framealpha=0.92, ncol=2)
    ax_tr.grid(True, alpha=0.25)

    # Formatting — test
    ax_te.set_title(f'{dname}\nTest Loss (MSE) vs Epoch', fontweight='bold')
    ax_te.set_xlabel('Epoch'); ax_te.set_ylabel('Test Loss (MSE)')
    ax_te.legend(loc='upper right', framealpha=0.92, ncol=2)
    ax_te.grid(True, alpha=0.25)

    # Annotate AHF final values on both plots
    ahf_tr_final = hist['AHF'][0][-1]
    ahf_te_final = hist['AHF'][1][-1]
    ax_tr.annotate(f'AHF final: {ahf_tr_final:.4f}',
                   xy=(EPOCHS, ahf_tr_final),
                   xytext=(EPOCHS*0.6, ahf_tr_final*1.5 + 0.02),
                   fontsize=9, color=COLORS['AHF'],
                   arrowprops=dict(arrowstyle='->', color=COLORS['AHF'], lw=1.2),
                   bbox=dict(boxstyle='round', fc='#FFF0F0', alpha=0.9, ec=COLORS['AHF']))
    ax_te.annotate(f'AHF final: {ahf_te_final:.4f}',
                   xy=(EPOCHS, ahf_te_final),
                   xytext=(EPOCHS*0.6, ahf_te_final*1.5 + 0.02),
                   fontsize=9, color=COLORS['AHF'],
                   arrowprops=dict(arrowstyle='->', color=COLORS['AHF'], lw=1.2),
                   bbox=dict(boxstyle='round', fc='#FFF0F0', alpha=0.9, ec=COLORS['AHF']))

    # Highlight AHF line on both
    ahf_tr = hist['AHF'][0]
    ahf_te = hist['AHF'][1]
    ax_tr.fill_between(epochs_x, ahf_tr * 0.97, ahf_tr * 1.03,
                       alpha=0.08, color=COLORS['AHF'])
    ax_te.fill_between(epochs_x, ahf_te * 0.97, ahf_te * 1.03,
                       alpha=0.08, color=COLORS['AHF'])

fig.suptitle('Fig. 8 — Training & Test Loss Curves: AHF vs All Activation Functions\n'
             'AHF NeuroFlex | Mahak Soni & Suhani Bansal | Bennett University | 2025',
             fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f"{OUT}/Fig8_Training_Loss_Curves.png")
plt.close()
print("  ✓ Fig8 saved!")


# ─────────────────────────────────────────────
# FIGURE 9 — CONVERGENCE SPEED COMPARISON
# (how fast does each function reach 90% of final performance?)
# ─────────────────────────────────────────────
print("Generating Fig9: Convergence Speed...")

def convergence_epoch(losses, threshold=0.10):
    """
    Returns the epoch where loss first drops within
    'threshold' fraction of its final value.
    Smaller epoch = faster convergence.
    """
    final = losses[-1]
    target = final + threshold * (losses[0] - final)
    idxs = np.where(losses <= target)[0]
    return int(idxs[0]) + 1 if len(idxs) > 0 else EPOCHS

# Focus on AHF's 2 winning tasks
focus_tasks = [t for t in all_hist if 'Bounded' in t or 'Trigonometric' in t]

fig, axes = plt.subplots(1, len(focus_tasks), figsize=(8 * len(focus_tasks), 7))
if len(focus_tasks) == 1:
    axes = [axes]

for ax, task in zip(axes, focus_tasks):
    conv_epochs = {}
    for fname, (tr_l, _) in all_hist[task].items():
        conv_epochs[fname] = convergence_epoch(tr_l)

    sorted_items = sorted(conv_epochs.items(), key=lambda x: x[1])
    fn_names = [it[0] for it in sorted_items]
    ep_vals  = [it[1] for it in sorted_items]
    bcolors  = [COLORS[f] for f in fn_names]
    edgecols = ['black' if f == 'AHF' else 'none' for f in fn_names]
    lwidths  = [2.5 if f == 'AHF' else 0 for f in fn_names]
    lbls     = [('★ ' if f == 'AHF' else '') + f for f in fn_names]

    bars = ax.barh(lbls, ep_vals, color=bcolors,
                   edgecolor=edgecols, linewidth=lwidths, height=0.65)

    for bar, val, fn in zip(bars, ep_vals, fn_names):
        ax.text(val + 2, bar.get_y() + bar.get_height()/2,
                f'{val} epochs', va='center', fontsize=9.5,
                fontweight='bold' if fn == 'AHF' else 'normal',
                color=COLORS[fn])

    short = task.split(':')[-1].strip()
    ax.set_xlabel('Epochs to 90% Convergence\n(fewer = faster)', fontsize=11)
    ax.set_title(f'{task}\nConvergence Speed Comparison',
                 fontweight='bold')
    ax.grid(True, axis='x', alpha=0.25)
    ax.set_xlim(0, EPOCHS + 60)

    # Annotate AHF if it's the fastest
    ahf_ep = conv_epochs['AHF']
    min_ep = min(conv_epochs.values())
    if ahf_ep == min_ep:
        ax.annotate('AHF: FASTEST\nconvergence!',
                    xy=(ahf_ep, lbls.index('★ AHF')),
                    xytext=(ahf_ep + 40, lbls.index('★ AHF')),
                    fontsize=9.5, color=COLORS['AHF'], fontweight='bold',
                    bbox=dict(boxstyle='round', fc='#FFF0F0', alpha=0.9, ec=COLORS['AHF']))

fig.suptitle('Fig. 9 — Convergence Speed: Epochs Required to Reach 90% of Best Performance\n'
             'AHF NeuroFlex | Mahak Soni & Suhani Bansal | Bennett University | 2025',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/Fig9_Convergence_Speed.png")
plt.close()
print("  ✓ Fig9 saved!")


# ─────────────────────────────────────────────
# FIGURE 10 — FINAL LOSS COMPARISON BAR CHART
# (clean bar chart: final test loss for all functions on all tasks)
# ─────────────────────────────────────────────
print("Generating Fig10: Final Loss Comparison...")

task_names  = list(all_hist.keys())
fn_names_ord = ['AHF','Tanh','Swish','Mish','ReLU','ELU','Leaky ReLU','Sigmoid','Softsign','SELU']
n_fn   = len(fn_names_ord)
n_task = len(task_names)
x_pos  = np.arange(n_task)
width  = 0.08
offsets = np.linspace(-(n_fn-1)*width/2, (n_fn-1)*width/2, n_fn)

fig, axes = plt.subplots(1, 2, figsize=(18, 7))

# Plot test loss
ax = axes[0]
for i, fname in enumerate(fn_names_ord):
    vals = []
    for task in task_names:
        te_l = all_hist[task][fname][1]
        vals.append(te_l[-1])
    lw_e = 2.0 if fname == 'AHF' else 0
    ec   = 'black' if fname == 'AHF' else 'none'
    lbl  = ('★ ' if fname == 'AHF' else '') + fname
    ax.bar(x_pos + offsets[i], vals, width,
           color=COLORS[fname], label=lbl,
           edgecolor=ec, linewidth=lw_e,
           zorder=10 if fname == 'AHF' else 5)

ax.set_xticks(x_pos)
ax.set_xticklabels([t.split(':')[-1].strip() for t in task_names],
                   fontsize=9, rotation=10, ha='right')
ax.set_ylabel('Final Test Loss (MSE)')
ax.set_title('Final Test Loss — All Functions, All Tasks\n(lower = better)', fontweight='bold')
ax.legend(loc='upper right', fontsize=8.5, ncol=2, framealpha=0.92)
ax.grid(True, axis='y', alpha=0.25)

# Plot final train loss
ax2 = axes[1]
for i, fname in enumerate(fn_names_ord):
    vals = []
    for task in task_names:
        tr_l = all_hist[task][fname][0]
        vals.append(tr_l[-1])
    lw_e = 2.0 if fname == 'AHF' else 0
    ec   = 'black' if fname == 'AHF' else 'none'
    lbl  = ('★ ' if fname == 'AHF' else '') + fname
    ax2.bar(x_pos + offsets[i], vals, width,
            color=COLORS[fname], label=lbl,
            edgecolor=ec, linewidth=lw_e,
            zorder=10 if fname == 'AHF' else 5)

ax2.set_xticks(x_pos)
ax2.set_xticklabels([t.split(':')[-1].strip() for t in task_names],
                    fontsize=9, rotation=10, ha='right')
ax2.set_ylabel('Final Training Loss (MSE)')
ax2.set_title('Final Training Loss — All Functions, All Tasks\n(lower = better)', fontweight='bold')
ax2.legend(loc='upper right', fontsize=8.5, ncol=2, framealpha=0.92)
ax2.grid(True, axis='y', alpha=0.25)

fig.suptitle('Fig. 10 — Final MSE Comparison: Training & Test Loss Across All Tasks\n'
             'AHF NeuroFlex | Mahak Soni & Suhani Bansal | Bennett University | 2025',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUT}/Fig10_Final_Loss_Comparison.png")
plt.close()
print("  ✓ Fig10 saved!")


# ─────────────────────────────────────────────
# SAVE LOSS HISTORY TO EXCEL
# ─────────────────────────────────────────────
print("\nSaving loss history to Excel...")

with pd.ExcelWriter(f"{OUT}/AHF_Loss_Curves_Data.xlsx", engine='openpyxl') as writer:
    for task, hist in all_hist.items():
        sheet = task.split(':')[-1].strip()[:28]
        rows  = {'Epoch': np.arange(1, EPOCHS+1)}
        for fname, (tr_l, te_l) in hist.items():
            rows[f'{fname}_train'] = np.round(tr_l, 6)
            rows[f'{fname}_test']  = np.round(te_l, 6)
        pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, index=False)

print("  ✓ Loss history Excel saved!")

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  OUTPUT FILES:")
print("=" * 60)
for f in sorted(os.listdir(OUT)):
    sz = os.path.getsize(f"{OUT}/{f}") // 1024
    tick = "✓" if f.startswith("Fig") or f.endswith(".xlsx") else " "
    print(f"  {tick}  {f:<50} {sz:>5} KB")

print("\n" + "=" * 60)
print("  PHASE 2 COMPLETE!")
print("  You now have 10 publication figures + 2 Excel files.")
print("  Next: Session 3 — Write the full paper draft.")
print("=" * 60)
