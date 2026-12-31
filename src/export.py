from pathlib import Path
import torch
from policy_export import Policy

p=Path(__file__).resolve().parent
source=p/'run/best.pt' if (p/'run/best.pt').exists() else p/'selected/best.pt'
ck=torch.load(source,map_location='cpu',weights_only=True)
torch.jit.save(torch.jit.script(Policy(ck['actor']).eval()),str(p/'exported_policy.pt'))
print('Exported update',ck['report']['update'])
