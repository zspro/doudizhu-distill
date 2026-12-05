"""独立复算某个 checkpoint 的一致率/后悔值，不依赖训练日志。

train.py 的验证集是按文件切尾巴，这里必须复刻同一刀，否则数字没法比。
"""
import argparse, glob, os, sys
import numpy as np
import torch
import torch.nn.functional as F

from paths import DATA                              # noqa: E402
import features as feat
from train import Student, load, action_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', default=str(DATA / 'parts/*.npz') + ',' + str(DATA / 'dagger1_*.npz'))
    ap.add_argument('--extra', default='', help='额外数据集，比如 dagger_probe.npz')
    ap.add_argument('--val-frac', type=float, default=0.08)
    args = ap.parse_args()

    paths = []
    for g in args.data.split(','):
        paths.extend(glob.glob(g))
    paths.sort()
    state, cnt, typ, rank, off, score, src, names = load(paths)
    n = len(state)
    k = np.diff(off)
    ck = torch.load(args.ckpt, map_location='cpu')
    model = Student(ck['h'], ck['h2'])
    model.load_state_dict(ck['model'])
    model.eval()
    tau = ck.get('tau', 0.2)

    def report(tag, idx):
        idx = idx[k[idx] >= 2]
        if len(idx) < 50:
            return
        hit = tot = 0
        reg = 0.0
        regs = []
        for s in range(0, len(idx), 512):
            bi = idx[s:s + 512]
            ks = k[bi]
            K = int(ks.max())
            B = len(bi)
            act = torch.zeros(B, K, feat.ACT_DIM)
            tgt = torch.zeros(B, K)
            mask = torch.zeros(B, K)
            for j, i in enumerate(bi):
                lo, hi = off[i], off[i + 1]
                act[j, :hi - lo] = action_features(cnt[lo:hi], typ[lo:hi], rank[lo:hi])
                tgt[j, :hi - lo] = torch.from_numpy(score[lo:hi])
                mask[j, :hi - lo] = 1.0
            st = torch.from_numpy(state[bi])
            with torch.no_grad():
                out = model(st, act) * mask - (1 - mask) * 1e4
            tm = tgt * mask - (1 - mask) * 1e4
            pick = out.argmax(1, keepdim=True)
            r = (tm.max(1).values - tm.gather(1, pick).squeeze(1)).abs()
            hit += (pick.squeeze(1) == tm.argmax(1)).sum().item()
            reg += r.sum().item()
            regs.append(r.numpy())
            tot += B
        rr = np.concatenate(regs)
        print('%-22s 一致率 %.3f  后悔均值 %.5f  中位 %.5f  p90 %.5f  (%d 条)'
              % (tag, hit / tot, reg / tot, np.median(rr), np.percentile(rr, 90), tot))

    val_mask = np.zeros(n, bool)
    for j in range(len(paths)):
        idx = np.where(src == j)[0]
        val_mask[idx[int(len(idx) * (1 - args.val_frac)):]] = True

    report('合计', np.where(val_mask)[0])
    for j, nm in enumerate(names):
        if nm.startswith('dagger'):
            report('DAgger ' + nm, np.where(val_mask & (src == j))[0])
            break
    report('老师自对弈', np.where(val_mask & np.array([not nm.startswith('dagger') for nm in names])[src])[0])

    if args.extra:
        state2, cnt2, typ2, rank2, off2, score2, src2, names2 = load([args.extra])
        globals()['state'], globals()['cnt'], globals()['typ'], globals()['rank'], globals()['off'], globals()['score'], globals()['k'] = state2, cnt2, typ2, rank2, off2, score2, np.diff(off2)
        report('额外 ' + os.path.basename(args.extra), np.arange(len(state2)))


if __name__ == '__main__':
    main()
