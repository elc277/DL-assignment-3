"""Generate report figures for Assignment 3B, Q7--Q9.

Run: python generate_graphs.py
Requires: matplotlib. No training or GPU is required.
Values are copied from the recorded CPU pilot and CUDA experiment logs.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False,
    'pdf.fonttype': 42, 'figure.dpi': 150,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def comparison(labels, first, second, legends, name):
    fig, ax = plt.subplots(figsize=(6.1, 3.5))
    x = list(range(len(labels)))
    width = 0.34
    a = ax.bar([i - width/2 for i in x], first, width,
               color='0.72', edgecolor='0.3', label=legends[0])
    b = ax.bar([i + width/2 for i in x], second, width,
               color='0.25', edgecolor='0.2', label=legends[1])
    for bars in (a, b):
        ax.bar_label(bars, fmt='%.2f%%', padding=3, fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Best validation accuracy (%)')
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01),
              ncol=2, frameon=False, fontsize=9)
    save(fig, name)


# Q7: best validation accuracy, recorded CPU pilot and CUDA summary.csv.
comparison(['IMDb', 'IMDb-synth', 'XOR'],
           [83.70, 67.852, 74.98], [87.46, 100, 100],
           ['Simple attention', 'Multi-head attention'], 'q7_attention_comparison')

# Q8: all three matched pairs from cpu_pilot/summary.csv.
comparison(['Seed 0\nLR 0.001', 'Seed 0\nLR 0.003', 'Seed 1\nLR 0.001'],
           [74.98, 74.98, 75.012], [100, 100, 100],
           ['Without positions', 'With positions'], 'q8_position_embeddings')

# Q9: original ten-epoch CUDA metrics; baseline is Q3's epoch-5 accuracy.
epochs = list(range(1, 11))
accuracy = [73.48, 75.18, 83.42, 84.08, 84.16, 85.02, 83.52, 84.66, 85.72, 85.84]
train_loss = [0.6745794098317623, 0.4913544025272131, 0.38880670324862004,
              0.3306592808678746, 0.2883175569333136, 0.25080967419818045,
              0.21974964588880538, 0.1958086069410667, 0.16524335075784474,
              0.14555994394998997]
val_loss = [0.5607024580478668, 0.5247375372648239, 0.3814835193514824,
            0.3736738208174705, 0.38792287147045135, 0.3899828382313251,
            0.4616041080504656, 0.47266191539168356, 0.4248816323369741,
            0.535792130805552]

fig, ax = plt.subplots(figsize=(4.3, 3.4))
ax.plot(epochs, accuracy, 'o-', color='0.15', markersize=4, label='Transformer')
ax.axhline(88.46, color='0.5', linestyle='--', label='Q3 baseline (88.46%)')
ax.set(xlabel='Epoch', ylabel='Validation accuracy (%)', ylim=(70, 92), xticks=epochs)
ax.grid(alpha=.2)
ax.legend(frameon=False, fontsize=9, loc='lower right')
save(fig, 'q9_accuracy')

fig, ax = plt.subplots(figsize=(4.3, 3.4))
ax.plot(epochs, train_loss, 'o-', color='0.15', markersize=4, label='Training loss')
ax.plot(epochs, val_loss, 's--', color='0.5', markersize=4, label='Validation loss')
ax.set(xlabel='Epoch', ylabel='Cross-entropy loss', xticks=epochs, ylim=(0, .75))
ax.grid(alpha=.2)
ax.legend(frameon=False, fontsize=9)
save(fig, 'q9_loss')

print(f'Generated four plots (PDF and PNG) in {OUT}')
