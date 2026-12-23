"""CPU-only review; original model and evidence are never modified."""
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
source = (here / 'online_model.py').read_text(encoding='utf-8')
source = source.rsplit('\nmain()', 1)[0]
original = {}
exec(compile(source, 'original_model', 'exec'), original)
old = 'mm = mma_mask(blk)[None, None, :]'
new = '''first_blk = np.where(valid.all(1), S // 128 - 1, msb)
        widths = np.where(first_blk == blk, 8 * MMA_R1, 8 * MMA_R2)
        mm = (np.arange(128)[None, :] < widths[:, None])[None, :, :]'''
assert source.count(old) == 1
fixed = {}
exec(compile(source.replace(old, new), 'first_processed_block_model', 'exec'), fixed)

out = {'scope': 'CPU model sensitivity, not GPU validation',
       'sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in here.iterdir() if p.is_file() and p.suffix in ('.py', '.h', '.json')
                  and p.name != 'audit_result.json'}}
S = 1024
out['mma_columns_per_causal_rowblock'] = [
    {'query_block': b, 'original': 96 + b * 32,
     'correct_first_processed': 96 + b * 32,
     'location_original_96': 0, 'location_correct_96': b} for b in range(8)]
out['controls_original'] = original['controls']()
out['controls_fixed_mapping'] = fixed['controls']()

# Activate a late max increase while holding MMA coverage of the two end blocks
# equal. This avoids conflating block order with the incorrect 96/32 mapping.
equal = {}
exec(compile(source.replace('MMA_R1, MMA_R2 = 12, 4', 'MMA_R1, MMA_R2 = 4, 4'),
             'equal_ratio_control', 'exec'), equal)
out['controls_equal_ratio'] = equal['controls']()

# RZ of the FMA residue is not an exact operation in general.
ms = np.linspace(0.01, 2000, 200001, dtype=np.float32)
lam = original['LAM']
off = -(ms * lam)
x = (ms.astype(np.float64) * float(lam) + off.astype(np.float64)).astype(np.float32)
rx = original['rz'](x)
idx = int(np.argmax(np.abs(rx - x)))
out['fma_max_residual'] = {'nonexact_rz_count': int(np.count_nonzero(rx != x)),
    'n': int(ms.size), 'm': float(ms[idx]), 'x_max': float(x[idx]),
    'rz_x_max': float(rx[idx]), 'max_abs_rz_difference': float(abs(rx[idx] - x[idx]))}

out['costs'] = []
text = (here.parent / 'raw' / 'cost_sweep.txt').read_text(encoding='utf-8')
rows = re.findall(r'^(C|D|Dc1) B=(\d) causal=(\d).*avg_ms=([\d.]+)$', text, re.M)
assert len(rows) == 36
for b in (1, 4):
    for causal in (1, 0):
        med = {v: statistics.median(float(t) for name, bs, cs, t in rows
               if name == v and int(bs) == b and int(cs) == causal)
               for v in ('C', 'D', 'Dc1')}
        out['costs'].append({'B': b, 'causal': bool(causal), 'median_ms': med,
            'D_latency_change_pct': 100 * (med['D'] / med['C'] - 1),
            'Dc1_latency_change_pct': 100 * (med['Dc1'] / med['C'] - 1),
            'D_speedup_pct': 100 * (med['C'] / med['D'] - 1)})

if '--real' in sys.argv:
    out['real_cells_fixed_mapping'] = {}
    for cell, pre, causal, batch in original['CASES']:
        out['real_cells_fixed_mapping'][pre] = fixed['cell_run'](cell, batch, causal)
        print('completed', pre, flush=True)

(here / 'audit_result.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in out.items() if k not in
    ('sha256', 'controls_original', 'controls_fixed_mapping', 'controls_equal_ratio')}, indent=2))
