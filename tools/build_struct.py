
# 把「每个候选动作打完后残余手牌的结构特征」预算一遍存盘，训练时直接切片取，
# 省掉每次 epoch 都跑一遍 Python 循环（那是训练慢 3 倍的原因）。
import glob, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import DATA                              # noqa: E402
import features as feat
from train import load

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--data', default=str(DATA / 'pdp2/*.npz') + ',' + str(DATA / 'pdd/*.npz') + ','
                                   + str(DATA / 'pdd2/*.npz') + ',' + str(DATA / 'pdd3/*.npz'))
ap.add_argument('--out', default=str(DATA / 'struct.npy'))
ap.add_argument('--meta', default=str(DATA / 'struct_meta.json'))
args = ap.parse_args()
# 顺序必须和 train.py 一模一样（那边是把各组的 glob 汇总后全局排序），
# 否则切出来的结构特征是别人的牌 —— 位置一旦错，训练全程都在喂错数据，
# 表面上只是「效果差一点」，很难看出来。所以这里也全局排序。
paths = []
for g in args.data.split(','):
    paths.extend(glob.glob(g))
paths.sort()
state, cnt, typ, rank, off, score, src, names = load(paths, 0)
n = len(state)
nc = len(score)
print('样本 %d 候选 %d' % (n, nc), flush=True)

out = np.zeros((nc, feat.STRUCT_DIM), np.float32)
myhand = np.rint(state[:, :feat.NR] * 4).astype(np.int64)
t0 = time.time()
for i in range(n):
    lo, hi = off[i], off[i + 1]
    h = myhand[i]
    for j in range(lo, hi):
        rem = [int(h[k]) - int(cnt[j][k]) for k in range(feat.NR)]
        for k in range(feat.NR):
            if rem[k] < 0:
                rem[k] = 0
        out[j] = feat.hand_struct(rem)
    if (i + 1) % 100000 == 0:
        print('  %d/%d  %.0fs' % (i + 1, n, time.time() - t0), flush=True)

# 存盘前自检：随机抽若干行重算一遍，防止顺序错位再悄悄混进训练
chk = np.random.RandomState(0).choice(nc, min(2000, nc), replace=False)
sample_of = np.searchsorted(off, chk, side='right') - 1
bad = 0
for r, s in zip(chk, sample_of):
    rem = [int(myhand[s][k]) - int(cnt[r][k]) for k in range(feat.NR)]
    rem = [v if v > 0 else 0 for v in rem]
    if np.abs(np.asarray(feat.hand_struct(rem), np.float32) - out[r]).max() > 1e-6:
        bad += 1
print('自检 %d 行，不匹配 %d' % (len(chk), bad), flush=True)
assert bad == 0, '结构特征自检失败，不要用这个缓存'

np.save(args.out, out)
json.dump({'paths': paths, 'files': len(paths), 'samples': n, 'cands': nc},
          open(args.meta, 'w'))
print('done %.0fs -> %s' % (time.time() - t0, out.shape), flush=True)
