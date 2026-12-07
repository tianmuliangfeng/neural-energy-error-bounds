"""Rebuild the three ordinary tanh networks and compare every frozen weight.

Run `python -B phase5_train_check.py` to verify training weights and histories.
Add `--timings` to record three cold, rotated training runs. The dense model
includes the cost of obtaining the centered network used for its initialization.
This process needs only the Python standard library, including its Decimal exp.
"""

import argparse
import csv
import gc
import json
import platform
from statistics import median
from time import perf_counter

from phase5_train import F, HERE, fit
from phase5_train_dense import fit_dense


def check_files(stem, network, history):
    expected = json.loads((HERE / f'phase5_weights_{stem}.json').read_text(encoding='utf-8'))
    with (HERE / f'phase5_train_{stem}.csv').open(encoding='utf-8', newline='') as stream:
        expected_history = list(csv.DictReader(stream))
    actual_history = [{k:str(v) for k,v in row.items()} for row in history]
    if network != expected or actual_history != expected_history:
        raise AssertionError(f'Frozen weights or convergence history differ for {stem}')


def train_and_check(stem):
    interface = F(2,5) if stem == 'offcenter' else F(1,2)
    start = perf_counter()
    base, base_hist = fit('constant', F(2), interface, 4, cells=32)
    split = perf_counter()
    if stem == 'dense':
        network, history = fit_dense(base, cells=16)
        end = perf_counter()
        check_files('centered', base, base_hist)
        check_files('dense', network, history)
    else:
        end = split
        check_files(stem, base, base_hist)
    return dict(axis_fit_sec=split-start, oblique_extension_sec=end-split, total_sec=end-start)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timings', action='store_true', help='record three repeats and their training costs')
    args = parser.parse_args()
    models = ('centered', 'offcenter', 'dense')
    repeats = 3 if args.timings else 1
    rows = []
    for repeat in range(repeats):
        for slot, name in enumerate(models[repeat:]+models[:repeat]):
            gc.collect()
            costs = train_and_check(name)
            rows.append(dict(model=name, round=repeat+1, slot=slot+1, python=platform.python_version(),
                             platform=platform.platform(), decimal_digits=45, **costs))
    for name in models:
        total = median(r['total_sec'] for r in rows if r['model'] == name)
        print(f'{name}: exact weights and history match, training {total:.6f}s')
    if args.timings:
        with (HERE/'phase5_train_timing.csv').open('w',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
