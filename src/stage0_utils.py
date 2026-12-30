# -*- coding: utf-8 -*-
import torch


def quiet_extract(model, patients):
    logits_list, gts, lens = [], [], []
    with torch.no_grad():
        for patient in patients:
            lens.append(len(patient))
            for adm_idx, adm in enumerate(patient):
                out = model(patient[:adm_idx + 1])
                if isinstance(out, tuple):
                    out = out[0]
                logits_list.append(out.squeeze(0).detach().cpu().numpy().astype('float32'))
                gts.append(list(map(int, adm[2])))
    import numpy as np
    return np.stack(logits_list), gts, lens
