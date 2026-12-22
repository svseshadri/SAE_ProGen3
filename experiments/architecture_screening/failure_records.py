"""Preserve measured failed prerequisite as a structured blocker, never backfill results."""
import hashlib,json
from pathlib import Path
p=Path('results/20261210/sprint4/behavior_aware.log');text=p.read_text()
if 'ValueError: Expected all MLP inputs to need grad.' not in text:raise ValueError('Expected backend failure absent')
out=p.parent/'behavior_aware';out.mkdir(exist_ok=True)
(out/'failure.json').write_text(json.dumps({'status':'BLOCKED','exception':'ValueError: Expected all MLP inputs to need grad.',
 'backend':'megablocks.layers.glu.backward','log':str(p),'log_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
 'finite_frozen_backbone_gradient_validation':'FAIL','accumulation_equivalence':'NOT RUN','optimizer_step':'NOT RUN','production_enabled':False,
 'scientific_limit':'Input-only gradients through the current frozen-weight fused MLP path are unsupported in this fixture. No upstream/backbone changes made.'},indent=2))
