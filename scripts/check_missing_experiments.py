#!/usr/bin/env python
"""
Check which experiments are missing and haven't completed.
"""

import json
from pathlib import Path
from collections import defaultdict

# Expected experiments
MODELS = ['logistic_regression', 'svm_rbf', 'svm_linear', 'random_forest', 'lightgbm', 'knn']
ENCODINGS = ['ordinal', 'onehot', 'fullseq', 'engineered']
DATASETS = ['noah', 'cleaned']

results_dir = Path('results/comparison')

print("="*70)
print("EXPERIMENT STATUS CHECK")
print("="*70)

# Check what exists
existing = list(results_dir.glob('*.json'))
existing_keys = set()
for f in existing:
    # Parse filename: encoding_model_dataset.json
    parts = f.stem.split('_')
    if len(parts) >= 3:
        encoding = parts[0]
        dataset = parts[-1]
        model = '_'.join(parts[1:-1])
        existing_keys.add((encoding, model, dataset))

# Track missing by category
missing_by_model = defaultdict(list)
missing_by_encoding = defaultdict(list)
missing_by_dataset = defaultdict(list)
all_missing = []

total = len(MODELS) * len(ENCODINGS) * len(DATASETS)
completed = len(existing)

for dataset in DATASETS:
    for model in MODELS:
        for encoding in ENCODINGS:
            key = (encoding, model, dataset)
            if key not in existing_keys:
                all_missing.append(key)
                missing_by_model[model].append((encoding, dataset))
                missing_by_encoding[encoding].append((model, dataset))
                missing_by_dataset[dataset].append((model, encoding))

print(f"\n📊 Overall Progress:")
print(f"  Completed: {completed}/{total} ({100*completed/total:.1f}%)")
print(f"  Missing:   {len(all_missing)}/{total} ({100*len(all_missing)/total:.1f}%)")

print(f"\n📁 Missing by Dataset:")
for dataset in DATASETS:
    missing = missing_by_dataset[dataset]
    if missing:
        print(f"  {dataset}: {len(missing)} missing")
        for model, encoding in sorted(missing)[:10]:
            print(f"    - {model} / {encoding}")
        if len(missing) > 10:
            print(f"    ... and {len(missing)-10} more")

print(f"\n🤖 Missing by Model:")
for model in MODELS:
    missing = missing_by_model[model]
    if missing:
        print(f"  {model}: {len(missing)} missing")
        for encoding, dataset in sorted(missing):
            print(f"    - {encoding} / {dataset}")

print(f"\n🔤 Missing by Encoding:")
for encoding in ENCODINGS:
    missing = missing_by_encoding[encoding]
    if missing:
        print(f"  {encoding}: {len(missing)} missing")

# Load timing info from completed experiments
print(f"\n⏱️  Estimated completion times (from completed experiments):")
timing_by_model = defaultdict(list)

for f in existing:
    try:
        with open(f, 'r') as file:
            data = json.load(file)
            # Try to estimate timing if available
            if 'seed_results' in data:
                n_seeds = len(data['seed_results'])
                n_folds = data.get('n_outer_folds', 5)
                # Rough estimate: each seed-fold takes time
                parts = f.stem.split('_')
                if len(parts) >= 3:
                    model = '_'.join(parts[1:-1])
                    encoding = parts[0]
                    dataset = parts[-1]
                    timing_by_model[model].append((encoding, dataset, f.name))
    except:
        pass

if timing_by_model:
    print(f"\n  Completed experiments by model:")
    for model in MODELS:
        if model in timing_by_model:
            print(f"    {model}: {len(timing_by_model[model])} completed")
        else:
            print(f"    {model}: 0 completed ⚠️")

# Identify likely culprits
print(f"\n🔍 Analysis:")
noah_missing = len(missing_by_dataset['noah'])
cleaned_missing = len(missing_by_dataset['cleaned'])

if cleaned_missing > noah_missing:
    print(f"  ⚠️  'cleaned' dataset ({cleaned_missing} missing) has more missing experiments than 'noah' ({noah_missing} missing)")
    print(f"  → Larger dataset (485 vs 337 samples) likely causing timeouts")

slow_models = []
for model in ['random_forest', 'lightgbm', 'knn']:
    if len(missing_by_model[model]) > 4:
        slow_models.append(model)

if slow_models:
    print(f"  ⚠️  Models with many missing experiments: {', '.join(slow_models)}")
    print(f"  → These models are likely taking too long with current settings")

print(f"\n💡 Recommendations:")
print(f"  1. Re-run with: python scripts/run_comparison.py \\")
print(f"       --models {' '.join(sorted(missing_by_model.keys())[:3])} \\")
print(f"       --encodings {' '.join(sorted(missing_by_encoding.keys())[:2])} \\")
print(f"       --data-sources cleaned \\")
print(f"       --n-trials 30  # Reduce from 50")
print(f"       --seeds 42  # Use single seed for speed")
print(f"")
print(f"  2. Or continue full run (skips completed):")
print(f"     python scripts/run_comparison.py \\")
print(f"       --models {' '.join(MODELS)} \\")
print(f"       --encodings {' '.join(ENCODINGS)} \\")
print(f"       --data-sources cleaned \\")
print(f"       --n-trials 50 --seeds 42 123 456 789 1011")

print("="*70)
