import sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text()
old = 'states = [torch.stack([seen["layer"][layer][-1] for layer in layers]).float().cpu() for seen in (own, other)]'
new = '''# Each layer may sit on a card of its own, so every state is taken off its card before they are stacked
    states = [torch.stack([seen["layer"][layer][-1].float().cpu() for layer in layers]) for seen in (own, other)]'''
assert t.count(old) == 1
p.write_text(t.replace(old, new))
print("fixed", p)
