import os, sys, torch, numpy as np, dill
sys.path.insert(0, os.getcwd())
from unified_eval import load_base, collect_standard, evaluate, DEVICE
from models import GAMENet
base = load_base()
ckpt = r'C:/Users/JUNFA/Desktop/LLMDGTN_重新跑数据/baselines/baselines/saved/GAMENet_s2023/best.model'
model = GAMENet(base['voc_size'], base['ehr_adj'], base['ddi_adj'], emb_dim=64, device=DEVICE, ddi_in_memory=True).to(DEVICE)
model.load_state_dict(torch.load(ckpt, map_location='cpu'))
model.eval()
def fn(seq):
    with torch.no_grad():
        out = model(seq)
    return out.detach().cpu().numpy()[0]
preds = collect_standard(fn, base['eval'], base['voc_size'])
m, mv = evaluate(preds, base)
print('patient', {k: round(v,4) for k,v in m.items()})
print('visit  ', {k: round(v,4) for k,v in mv.items()})
