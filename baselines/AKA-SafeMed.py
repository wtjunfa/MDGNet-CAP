# -*- coding: utf-8 -*-
"""AKA-SafeMed 基线：SafeDrug 框架 + BiLSTM + 自注意力（复现）"""
import dill
import numpy as np
import argparse
from collections import defaultdict
from torch.optim import Adam
import os
import torch
import time
from models import AKASafeMedModel
from util import llprint, ddi_rate_score, buildMPNN
from util import Metrics
import torch.nn.functional as F

model_name = 'AKA-SafeMed'

parser = argparse.ArgumentParser()
parser.add_argument('--Test', action='store_true', default=False, help="test mode")
parser.add_argument('--noddi', action='store_true', default=False, help="noddi")
parser.add_argument('--model_name', type=str, default=model_name, help="model name")
parser.add_argument('--seed', type=int, default=1029, help='random seed')
parser.add_argument('--clean_val', action='store_true', default=False, help='use clean deduplicated validation subset')
parser.add_argument('--lr', type=float, default=5e-4, help='learning rate')
parser.add_argument('--target_ddi', type=float, default=0.06, help='target ddi')
parser.add_argument('--kp', type=float, default=0.05, help='coefficient of P signal')
parser.add_argument('--dim', type=int, default=64, help='dimension')
parser.add_argument('--datadir', type=str, default="../data/", help='dimension')
parser.add_argument('--cuda', type=int, default=-1, help='use cuda')
parser.add_argument('--early_stop', type=int, default=30, help='early stop number')

args = parser.parse_args()

torch.manual_seed(args.seed)
np.random.seed(args.seed)

if not os.path.exists(os.path.join("saved", args.model_name)):
    os.makedirs(os.path.join("saved", args.model_name))


def eval(model, data_eval, voc_size, metric_obj):
    model.eval()
    smm_record = []
    med_cnt, visit_cnt = 0, 0
    for step, input in enumerate(data_eval):
        y_gt, y_pred, y_pred_prob, y_pred_label = [], [], [], []
        for adm_idx, adm in enumerate(input):
            target_output, _ = model(input[:adm_idx + 1])
            y_gt_tmp = np.zeros(voc_size[2])
            y_gt_tmp[adm[2]] = 1
            y_gt.append(y_gt_tmp)
            target_output = F.sigmoid(target_output).detach().cpu().numpy()[0]
            y_pred_prob.append(target_output)
            y_pred_tmp = target_output.copy()
            y_pred_tmp[y_pred_tmp >= 0.5] = 1
            y_pred_tmp[y_pred_tmp < 0.5] = 0
            y_pred.append(y_pred_tmp)
            y_pred_label.append(sorted(np.where(y_pred_tmp == 1)[0]))
            visit_cnt += 1
            med_cnt += np.sum(y_pred_tmp)
        smm_record.append(y_pred_label)
        metric_obj.feed_data(np.array(y_gt), np.array(y_pred), np.array(y_pred_prob))
    ddi_rate = ddi_rate_score(smm_record, path=os.path.join(args.datadir, 'ddi_A_final.pkl'))
    metric_obj.set_data(save=args.Test)
    ja, prauc, avg_p, avg_r, avg_f1 = metric_obj.run()
    return ddi_rate, np.mean(ja), np.mean(prauc), np.mean(avg_p), np.mean(avg_r), np.mean(avg_f1), med_cnt / visit_cnt


def main():
    data_path = os.path.join(args.datadir, 'records_final.pkl')
    voc_path = os.path.join(args.datadir, 'voc_final.pkl')
    ehr_adj_path = os.path.join(args.datadir, 'ehr_adj_final.pkl')
    ddi_adj_path = os.path.join(args.datadir, 'ddi_A_final.pkl')
    ddi_mask_path = os.path.join(args.datadir, 'ddi_mask_H.pkl')
    molecule_path = os.path.join(args.datadir, 'atc3toSMILES.pkl')
    device = torch.device('cuda:' + str(args.cuda) if args.cuda > -1 else 'cpu')

    ddi_adj = np.array(dill.load(open(ddi_adj_path, 'rb')))
    ddi_mask_H = dill.load(open(ddi_mask_path, 'rb'))
    data = dill.load(open(data_path, 'rb'))
    molecule = dill.load(open(molecule_path, 'rb'))
    voc = dill.load(open(voc_path, 'rb'))
    diag_voc, pro_voc, med_voc = voc['diag_voc'], voc['pro_voc'], voc['med_voc']
    metric_obj = Metrics(data, med_voc, args)

    split_point = int(len(data) * 2 / 3)
    data_train = data[:split_point]
    eval_len = int(len(data[split_point:]) / 2)
    data_test = data[split_point:split_point + eval_len]
    data_eval = data[split_point + eval_len:]
    if getattr(args, 'clean_val', False):
        from clean_val_helper import clean_val_patients
        data_eval = clean_val_patients(data)

    MPNNSet, N_fingerprint, average_projection = buildMPNN(molecule, med_voc.idx2word, 2, device)
    voc_size = (len(diag_voc.idx2word), len(pro_voc.idx2word), len(med_voc.idx2word))

    model = AKASafeMedModel(voc_size, ddi_adj, ddi_mask_H, MPNNSet, N_fingerprint, average_projection, emb_dim=args.dim, device=device)
    model.to(device=device)
    optimizer = Adam(list(model.parameters()), lr=args.lr)

    history = defaultdict(list)
    best_epoch, best_ja = 0, 0
    EPOCH = 50
    for epoch in range(EPOCH):
        model.train()
        for step, input in enumerate(data_train):
            loss = 0
            for idx, adm in enumerate(input):
                seq_input = input[:idx + 1]
                loss_bce_target = np.zeros((1, voc_size[2]))
                loss_bce_target[:, adm[2]] = 1
                loss_multi_target = np.full((1, voc_size[2]), -1)
                for idx2, item in enumerate(adm[2]):
                    loss_multi_target[0][idx2] = item
                result, loss_ddi = model(seq_input)
                loss_bce = F.binary_cross_entropy_with_logits(result, torch.FloatTensor(loss_bce_target).to(device))
                loss_multi = F.multilabel_margin_loss(F.sigmoid(result), torch.LongTensor(loss_multi_target).to(device))
                result_np = F.sigmoid(result).detach().cpu().numpy()[0]
                result_np[result_np >= 0.5] = 1
                result_np[result_np < 0.5] = 0
                y_label = np.where(result_np == 1)[0]
                current_ddi_rate = ddi_rate_score([[y_label]], path=os.path.join(args.datadir, 'ddi_A_final.pkl'))
                if current_ddi_rate <= args.target_ddi or args.noddi:
                    loss = 0.95 * loss_bce + 0.05 * loss_multi
                else:
                    beta = min(0, 1 + (args.target_ddi - current_ddi_rate) / args.kp)
                    loss = beta * (0.95 * loss_bce + 0.05 * loss_multi) + (1 - beta) * loss_ddi
                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                optimizer.step()
            llprint('\rtraining step: {} / {}'.format(step, len(data_train)))
        print()
        ddi_rate, ja, prauc, avg_p, avg_r, avg_f1, avg_med = eval(model, data_eval, voc_size, metric_obj)
        history['ja'].append(ja)
        history['ddi_rate'].append(ddi_rate)
        history['avg_p'].append(avg_p)
        history['avg_r'].append(avg_r)
        history['avg_f1'].append(avg_f1)
        history['prauc'].append(prauc)
        history['med'].append(avg_med)
        print('epoch {}: ddi {:.4f}, ja {:.4f}, f1 {:.4f}, prauc {:.4f}, med {:.4f}'.format(
            epoch + 1, ddi_rate, ja, avg_f1, prauc, avg_med))
        if best_ja < ja:
            best_epoch = epoch
            best_ja = ja
            torch.save(model.state_dict(), open(os.path.join('saved', args.model_name, "best.model"), 'wb'))
        if epoch - best_epoch > args.early_stop:
            print("Early Stop...")
            break
    dill.dump(history, open(os.path.join('saved', args.model_name, 'history_{}.pkl'.format(args.model_name)), 'wb'))
    print('AKA-SafeMed done. best_epoch {}, best_ja {:.4f}'.format(best_epoch + 1, best_ja))


if __name__ == '__main__':
    main()
