"""把 AlphaDou 的选牌策略蒸馏成一个 100 维输入的小打分网络。

学生的形状：
    状态 68 -> H           （每个决策只算一次，所有动作共用）
    动作 32 -> H           （每个候选动作算一次）
    拼接 2H -> H2 -> 1     （每个候选动作算一次）
这样在设备端，共享部分只算一遍，动作部分按候选数摊开。

目标不是「学老师的 argmax」，而是「学老师在候选上的整条偏好分布」：
老师的分数先按样本做 z-score，再用温度 τ 做 softmax，学生拟合这个分布（KL）。
只学 argmax 会丢掉「几个动作差不多」这类信息，在牌局里恰恰最值钱。
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from paths import DATA, CKPT                        # noqa: E402
import features as feat                             # noqa: E402

NR, NT = feat.NR, feat.NT


def action_features(cnt, typ, rank, hand=None, act_dim=None):
    """(计数 15, 牌型 one-hot 16, 主牌点数 1) -> [M, 32]，必须和 features.action_vec 一致。

    hand 给的是「出完这一手之后剩下的手牌计数」[M, 15]，非零时再拼 10 维结构特征，
    宽度变成 42。结构特征是这次试验的核心：网络自己从 15 个计数里推不出
    「这手打完还剩几手能走完」，而这恰好是领出时最该看的东西。
    """
    m = cnt.shape[0]
    dim = act_dim or (feat.ACT_DIM_EXT if hand is not None else feat.ACT_DIM)
    out = torch.zeros(m, dim)
    out[:, :NR] = torch.from_numpy(cnt.astype(np.float32)) * 0.25
    out[torch.arange(m), NR + torch.from_numpy(typ.astype(np.int64))] = 1.0
    out[:, NR + NT] = torch.from_numpy(rank.astype(np.float32)) / 15.0
    if hand is not None and dim > feat.ACT_DIM_BASE:
        st = np.stack([feat.hand_struct([int(v) for v in row]) for row in hand])
        out[:, feat.ACT_DIM_BASE:] = torch.from_numpy(st.astype(np.float32))
    return out


def load_student(path):
    """按 ckpt 里第一层的宽度还原网络。

    v2 状态是 242 维，v1 是 116 维，两者混在一批脚本里（老 ckpt 还要能跑评估），
    所以宽度只能从权重形状里读，不能看当前 features.STATE_DIM。
    """
    ck = torch.load(path, map_location='cpu')
    sd = ck['model']['se.weight'].shape[1]
    ad = ck['model']['ae.weight'].shape[1]
    m = Student(ck['h'], ck['h2'], sd, ad, ck.get('head', 'mlp'), ck.get('rank', 64))
    m.load_state_dict(ck['model'])
    m.eval()
    return m


def load(paths, state_dim=0):
    """把多个 npz 拼成一份，同时记住每个样本来自哪个文件。

    记住来源是为了划验证集：DAgger 的数据是后补的，如果还按「时间顺序切尾巴」，
    整个 DAgger 部分都会落进验证集，验证一致率就变成在测学生自己的局面——
    数字会突然好看，但那不是真进步。
    """
    states, counts, types, ranks, offs, scores = [], [], [], [], [0], []
    src, names = [], []
    base = 0
    for j, p in enumerate(paths):
        d = np.load(p)
        # v1 数据 116 维、v2 数据 242 维，可以在读取时对齐到同一宽度
        states.append(d['state'][:, :state_dim] if state_dim else d['state'])
        counts.append(d['cnt'])
        types.append(d['typ'])
        ranks.append(d['rank'])
        scores.append(d['score'])
        o = d['off'][1:] + base
        offs.extend(o.tolist())
        base += len(d['score'])
        src.append(np.full(len(d['state']), j, np.int32))
        names.append(os.path.basename(p))
    return (np.concatenate(states).astype(np.float32),
            np.concatenate(counts), np.concatenate(types), np.concatenate(ranks),
            np.asarray(offs, np.int64), np.concatenate(scores).astype(np.float32),
            np.concatenate(src), names)


class Student(nn.Module):
    """三种打分头，区别只在「每个候选要花多少乘加」。

    笔上没有 JIT，一次决策的时间基本等于总乘加数，所以每个候选那一层是命门：
    原来 h2=192 时每个候选要 384*192 = 7.4 万次，占了整手 60% 以上。

    mlp   老结构，表达力最强，每个候选 2H*H2。
    skip  细脖子（H2 可以很小）+ 一条从状态/动作直通输出的线性路，
          每个候选 2H*H2；直通路让「这手牌本身好不好」不用挤过瓶颈。
    dot   状态和动作各投到 r 维，点乘。每个候选 H*r，比 mlp 便宜十几倍，
          但只能表达低秩的交互。
    """

    def __init__(self, h=128, h2=128, state_dim=None, act_dim=None, head='mlp', rank=64):
        super().__init__()
        self.state_dim = state_dim or feat.STATE_DIM
        self.act_dim = act_dim or feat.ACT_DIM
        self.head = head
        self.rank = rank
        self.se = nn.Linear(self.state_dim, h)
        self.ae = nn.Linear(self.act_dim, h)
        if head == 'dot':
            self.ps = nn.Linear(h, h2)
            self.pa = nn.Linear(h, h2)
            self.ls = nn.Linear(h, 1)
            self.la = nn.Linear(h, 1)
        elif head == 'lr':
            self.u = nn.Linear(2 * h, rank)
            self.v = nn.Linear(rank, h2)
            self.o = nn.Linear(h2, 1)
        else:
            self.h = nn.Linear(2 * h, h2)
            self.o = nn.Linear(h2, 1)
            if head == 'skip':
                self.ls = nn.Linear(h, 1)
                self.la = nn.Linear(h, 1)

    def forward(self, state, act):
        # state [B,68]  act [B,K,32]
        b, k, _ = act.shape
        s = torch.relu(self.se(state)).unsqueeze(1)          # [B,1,H]
        a = torch.relu(self.ae(act))                          # [B,K,H]
        if self.head == 'dot':
            p = self.ps(s.expand(b, k, -1))                   # [B,K,r]
            q = self.pa(a)
            out = (p * q).sum(-1) + self.ls(s).squeeze(-1) + self.la(a).squeeze(-1)
            return out
        x = torch.cat([s.expand(b, k, -1), a], dim=-1)
        if self.head == 'lr':
            # 低秩分解的 concat 层：2H -> r -> H2，保留中间的 relu（正是它比 dot 值钱）
            out = self.o(torch.relu(self.v(torch.relu(self.u(x))))).squeeze(-1)
            return out
        out = self.o(torch.relu(self.h(x))).squeeze(-1)        # [B,K]
        if self.head == 'skip':
            out = out + self.ls(s).squeeze(-1) + self.la(a).squeeze(-1)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(DATA / 'parts/*.npz'))
    ap.add_argument('--out', default=str(CKPT / 'student.pt'))
    ap.add_argument('--h', type=int, default=128)
    ap.add_argument('--h2', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=18)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--tau', type=float, default=0.35)
    ap.add_argument('--val-frac', type=float, default=0.08)
    ap.add_argument('--sched', default='cycle', choices=['cycle', 'const'])
    ap.add_argument('--init', default='', help='从这个 ckpt 热启动（接着练）')
    ap.add_argument('--dagger-weight', type=int, default=1,
                    help='DAgger 文件里的样本重复几遍（1 = 不额外加权）')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--state-dim', type=int, default=0,
                    help='只用状态向量的前 N 维（116 = 去掉出牌历史，用来做消融）')
    ap.add_argument('--act-ext', type=int, default=0,
                    help='动作特征拼上「出完后残余手牌」的 10 维结构特征（32 -> 42）')
    ap.add_argument('--state-ext', type=int, default=0,
                    help='状态里再拼上手牌本身的 10 维结构特征（116 -> 126）')
    ap.add_argument('--state-ext-file', default=str(DATA / 'handstruct.npy'),
                    help='手牌结构特征的缓存（没有就现算并存盘）')
    ap.add_argument('--score-file', default='',
                    help='用另一套候选打分当标签（集成蒸馏），行序必须和候选数组一致')
    ap.add_argument('--struct-cache', default='',
                    help='预算好的结构特征 npy（tools/build_struct.py 产出），给了就不现场算')
    ap.add_argument('--struct-meta', default='',
                    help='缓存对应的 meta json；给了就核对文件顺序，顺序不一致直接报错')
    ap.add_argument('--landlord-weight', type=float, default=1.0,
                    help='地主样本重复几遍。地主只占三分之一，但差距全在地主这边')
    ap.add_argument('--endgame-weight', type=float, default=1.0,
                    help='残局样本重复几遍。牌越少，一手错就定输赢，但样本只占两成')
    ap.add_argument('--endgame-tot', type=int, default=20,
                    help='三家合计剩几张牌算残局（状态里 0:15 是手牌、63/64 是上下家张数）')
    ap.add_argument('--rank', type=int, default=64, help='head=lr 时 concat 层的秩')
    ap.add_argument('--head', choices=['mlp', 'skip', 'dot', 'lr'], default='mlp',
                    help='打分头：mlp 老结构；skip 细脖子+直通；dot 低秩点乘（笔上快十几倍）')
    ap.add_argument('--role', choices=['all', 'landlord', 'farmer'], default='all',
                    help='只训某个身份的网络（地主/农民共用一张图，靠第 67 维区分）')
    args = ap.parse_args()

    paths = []
    for g in args.data.split(','):
        paths.extend(glob.glob(g))
    paths.sort()
    state, cnt, typ, rank, off, score, src, names = load(paths, args.state_dim)
    if args.score_file:
        # 教学标签换成另一套打分（比如学生集成的输出）：集成比单网强，但笔上跑不动四张网；
        # 蒸馏回单网通常能收回其中一多半，而推理还是 1 倍。
        sc2 = np.load(args.score_file)
        assert len(sc2) == len(score), '打分文件行数和候选数对不上'
        score = sc2
        print('标签换成 %s %s' % (args.score_file, sc2.shape))
    if args.state_ext:
        # 手牌本身的结构（几张单、几对、最少几手走完……）现在只能从 15 个计数里
        # 让网络自己推，动作那边已经证明这 10 维很有用，状态这边补上试试。
        if os.path.exists(args.state_ext_file):
            extra = np.load(args.state_ext_file)
            assert len(extra) == len(state), '手牌结构缓存行数对不上'
        else:
            hc = np.rint(state[:, :feat.NR] * 4).astype(np.int64)
            extra = np.stack([feat.hand_struct([int(v) for v in row]) for row in hc])
            extra = extra.astype(np.float32)
            np.save(args.state_ext_file, extra)
        state = np.concatenate([state, extra], 1).astype(np.float32)
        print('状态 %d 维（+手牌结构 %d 维）' % (state.shape[1], extra.shape[1]))
    n = len(state)
    k = np.diff(off)
    print('样本 %d  候选 %d  平均 %.2f  最大 %d' % (n, len(score), k.mean(), k.max()))

    # 每个文件各切尾巴当验证集，保证验证集里既有老师自对弈、也有 DAgger 的局面
    val_mask = np.zeros(n, bool)
    for j in range(len(paths)):
        idx = np.where(src == j)[0]
        val_mask[idx[int(len(idx) * (1 - args.val_frac)):]] = True

    # 只有一个候选的样本没有决策可学，训练时丢掉
    keep = np.where(k >= 2)[0]
    if args.role != 'all':
        land = state[keep][:, 67] > 0.5
        keep = keep[land] if args.role == 'landlord' else keep[~land]
    tr = keep[~val_mask[keep]]
    va = keep[val_mask[keep]]

    # DAgger 的样本来自学生自己的局面，正是上线时会见到的分布，重复几遍把它抬起来
    if args.dagger_weight > 1:
        for j, nm in enumerate(names):
            if nm.startswith('dagger'):
                sel = tr[src[tr] == j]
                tr = np.concatenate([tr] + [sel] * (args.dagger_weight - 1))
        tr = np.random.RandomState(args.seed).permutation(tr)
        print('DAgger 加权 x%d' % args.dagger_weight)
    if args.landlord_weight > 1:
        land = state[tr][:, 67] > 0.5
        tr = np.concatenate([tr] + [tr[land]] * int(args.landlord_weight - 1))
        tr = tr[np.random.RandomState(args.seed).permutation(len(tr))]
        print('地主样本加权 x%g（地主 %d 条）' % (args.landlord_weight, int(land.sum())))
    if args.endgame_weight > 1:
        tot = np.rint(state[:, :feat.NR].sum(1) * 4 + state[:, 63] * 20 + state[:, 64] * 20)
        eg = tr[tot[tr] <= args.endgame_tot]
        tr = np.concatenate([tr] + [eg] * int(args.endgame_weight - 1))
        tr = tr[np.random.RandomState(args.seed).permutation(len(tr))]
        print('残局加权 x%g（≤%d 张 %d 条）' % (args.endgame_weight, args.endgame_tot, len(eg)))
    print('训练 %d  验证 %d' % (len(tr), len(va)))

    # 分来源看一眼验证集构成，避免自我欺骗
    for j, nm in enumerate(names):
        nv = int((val_mask & (src == j)).sum())
        if nv:
            print('  验证集 %-18s %6d 条' % (nm, nv))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    ACT = feat.ACT_DIM_EXT if args.act_ext else feat.ACT_DIM
    SC = np.load(args.struct_cache) if args.struct_cache else None
    if SC is not None:
        assert len(SC) == len(score), '结构缓存和当前数据对不上'
        # 行号是按文件顺序拼出来的，两边顺序不同就等于把别人的残局特征喂进来，
        # 而且不会报错、只会让验证一致率莫名低几个点。所以顺序必须核对。
        if args.struct_meta:
            import json
            mp = json.load(open(args.struct_meta))['paths']
            assert mp == paths, '结构缓存的文件顺序和这次的数据不一致：\n  %s\n  %s' % (
                mp[:3], paths[:3])
        print('结构特征缓存 %s %s' % (SC.shape, args.struct_cache))
    model = Student(args.h, args.h2, state.shape[1], ACT, args.head, args.rank)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location='cpu')['model'])
        print('热启动 %s' % args.init, flush=True)
    nparam = sum(p.numel() for p in model.parameters())
    print('参数量 %d（%.1f KB @fp32，%.1f KB @int8）'
          % (nparam, nparam * 4 / 1024, nparam / 1024))

    def make_batch(idx):
        ks = k[idx]
        K = int(ks.max())
        B = len(idx)
        act = torch.zeros(B, K, ACT)
        tgt = torch.zeros(B, K)
        mask = torch.zeros(B, K)
        myhand = np.rint(state[idx][:, :NR] * 4).astype(np.int64) if args.act_ext else None
        for j, i in enumerate(idx):
            lo, hi = off[i], off[i + 1]
            if args.act_ext and SC is not None:
                act[j, :hi - lo] = action_features(cnt[lo:hi], typ[lo:hi], rank[lo:hi], act_dim=ACT)
                act[j, :hi - lo, feat.ACT_DIM_BASE:] = torch.from_numpy(SC[lo:hi])
            elif args.act_ext:
                rem = myhand[j][None, :] - cnt[lo:hi].astype(np.int64)
                np.clip(rem, 0, None, out=rem)
                act[j, :hi - lo] = action_features(cnt[lo:hi], typ[lo:hi], rank[lo:hi],
                                                  hand=rem, act_dim=ACT)
            else:
                act[j, :hi - lo] = action_features(cnt[lo:hi], typ[lo:hi], rank[lo:hi])
            tgt[j, :hi - lo] = torch.from_numpy(score[lo:hi])
            mask[j, :hi - lo] = 1.0
        st = torch.from_numpy(state[idx])
        return st, act, tgt, mask

    def soft_target(tgt, mask):
        m = mask.sum(1, keepdim=True)
        mu = (tgt * mask).sum(1, keepdim=True) / m
        var = (((tgt - mu) ** 2) * mask).sum(1, keepdim=True) / m
        z = (tgt - mu) / (var.sqrt() + 1e-6)
        z = z * mask - (1 - mask) * 1e4
        return torch.softmax(z / args.tau, dim=1)

    def evaluate(idx):
        model.eval()
        tot = hit = 0
        kl = 0.0
        regret = 0.0
        with torch.no_grad():
            for s in range(0, len(idx), 512):
                bi = idx[s:s + 512]
                st, act, tgt, mask = make_batch(bi)
                out = model(st, act) * mask - (1 - mask) * 1e4
                p = soft_target(tgt, mask)
                kl += F.kl_div(torch.log_softmax(out / args.tau, 1), p,
                               reduction='batchmean').item() * len(bi)
                tm = tgt * mask - (1 - mask) * 1e4
                pick = out.argmax(1, keepdim=True)
                regret += (tm.max(1).values - tm.gather(1, pick).squeeze(1)).sum().item()
                hit += (pick.squeeze(1) == tm.argmax(1)).sum().item()
                tot += len(bi)
        model.train()
        return hit / tot, kl / tot, regret / tot

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = int(math.ceil(len(tr) / args.batch))
    sched = None
    if args.sched == 'cycle':
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.15)

    model.train()
    best = -1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for ep in range(args.epochs):
        t0 = time.time()
        order = np.random.permutation(tr)
        # 按候选数分桶，减少 padding 浪费
        buckets = {}
        for i in order:
            buckets.setdefault(int(min(k[i], 64)) // 8, []).append(i)
        seq = []
        for b in np.random.permutation(sorted(buckets)):
            seq.extend(buckets[b])
        total_loss = 0.0
        nb = 0
        for s in range(0, len(seq), args.batch):
            bi = np.asarray(seq[s:s + args.batch])
            st, act, tgt, mask = make_batch(bi)
            out = model(st, act) * mask - (1 - mask) * 1e4
            p = soft_target(tgt, mask)
            loss = F.kl_div(torch.log_softmax(out / args.tau, 1), p, reduction='batchmean')
            # 加一点 argmax 上的交叉熵，等价性优先
            ce = F.cross_entropy(out, (tgt * mask - (1 - mask) * 1e4).argmax(1))
            loss = loss + 0.3 * ce
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if sched is not None:
                sched.step()
            total_loss += loss.item()
            nb += 1
        if (ep + 1) % 2 == 0 or ep == args.epochs - 1:
            agg, kl, reg = evaluate(va)
            print('ep%02d  loss %.4f  val一致率 %.3f  KL %.4f  后悔值 %.5f  %.0fs'
                  % (ep + 1, total_loss / nb, agg, kl, reg, time.time() - t0), flush=True)
            if (ep + 1) % 4 == 0 or ep == args.epochs - 1:
                # 分来源拆开看：老师自对弈的局面和 DAgger 的局面难度不一样，
                # 混在一起报一个数会掩盖「只在某一种局面上变好」
                for j, nm in enumerate(names):
                    sub = va[src[va] == j]
                    if len(sub) >= 300:
                        a2, _, r2 = evaluate(sub)
                        print('        %-18s 一致率 %.3f  后悔值 %.5f  (%d 条)'
                              % (nm, a2, r2, len(sub)), flush=True)
            if agg > best:
                best = agg
                torch.save(dict(model=model.state_dict(), h=args.h, h2=args.h2,
                                tau=args.tau, head=args.head, rank=args.rank), args.out)
        else:
            print('ep%02d  loss %.4f  %.0fs' % (ep + 1, total_loss / nb, time.time() - t0), flush=True)

    print('最佳验证一致率 %.3f -> %s' % (best, args.out))
    ck = torch.load(args.out)
    print('保存参数量', sum(v.numel() for v in ck['model'].values()))


if __name__ == '__main__':
    main()
