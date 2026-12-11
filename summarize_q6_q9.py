import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else 'results_q6_q9')
files = sorted(root.glob('*/summary.json'))
if not files:
    raise SystemExit(f'No completed experiment summaries in {root}')
fields = ['dataset', 'model', 'seed', 'epochs', 'batch_size', 'lr', 'emb_dim', 'heads', 'max_length', 'dropout', 'device', 'best_epoch', 'best_accuracy', 'final_accuracy']
rows = [{k: json.loads(f.read_text())[k] for k in fields} for f in files]
with (root / 'summary.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
for r in rows:
    print(f"{r['dataset']:12s} {r['model']:12s} seed={r['seed']} lr={r['lr']} emb={r['emb_dim']} best={r['best_accuracy']:.2%} (epoch {r['best_epoch']}) final={r['final_accuracy']:.2%}")
