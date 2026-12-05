# 用多个学生 ckpt 的集成，给已有样本重新打软标签（推理期集成的蒸馏）
# 用法: python3 tools/relabel_ens.py --data 'a/*.npz,b/*.npz' --ckpts x.pt,y.pt --out-dir data/ens
import argparse, glob, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO                              # noqa: E402
import train as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--ckpts', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--batch', type=int, default=256)
    args = ap.parse_args()

    models = []
    for ck in args.ckpts.split(','):
        d = torch.load(ck, map_location='cpu')
        m = T.Student(d['h'], d['h2'])
        m.load_state_dict(d['model'])
        m.eval()
        models.append(m)
    print('集成 %d 个模型' % len(models), flush=True)

    paths = []
    for g in args.data.split(','):
        paths.extend(glob.glob(g))
    paths.sort()
    os.makedirs(args.out_dir, exist_ok=True)

    for p in paths:
        d = np.load(p)
        state = d['state'].astype(np.float32)
        cnt, typ, rank, off = d['cnt'], d['typ'], d['rank'], d['off']
        n = len(state)
        new = np.zeros(len(d['score']), np.float32)
        kk = np.diff(off)
        for s in range(0, n, args.batch):
            bi = np.arange(s, min(s + args.batch, n))
            ks = kk[bi]
            K = int(ks.max())
            act = np.zeros((len(bi), K, T.feat.ACT_DIM), np.float32)
            for j, i in enumerate(bi):
                lo, hi = off[i], off[i + 1]
                if hi > lo:
                    act[j, :hi - lo] = T.action_features(cnt[lo:hi], typ[lo:hi], rank[lo:hi]).numpy()
            st = torch.from_numpy(state[bi])
            at = torch.from_numpy(act)
            tot = None
            with torch.no_grad():
                for m in models:
                    o = m(st, at).numpy()
                    for j in range(len(bi)):
                        k = int(ks[j])
                        v = o[j, :k]
                        o[j, :k] = (v - v.mean()) / (v.std() + 1e-6)
                    tot = o if tot is None else tot + o
            for j, i in enumerate(bi):
                lo, hi = off[i], off[i + 1]
                new[lo:hi] = tot[j, :hi - lo]
        out = os.path.join(args.out_dir, os.path.basename(p))
        np.savez_compressed(out, state=d['state'], cnt=cnt, typ=typ, rank=rank,
                            off=off, score=new.astype(np.float16))
        print('  %s  %d 样本' % (out, n), flush=True)


if __name__ == '__main__':
    main()
