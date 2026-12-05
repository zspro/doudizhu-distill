# 多老师集成打标：DouZero(ONNX) + AlphaDou(torch) 各给候选打分，z-score 后加权平均
# 用法: python3 gen_multi.py --mode self|dagger --deals N --seed S --out X.npz [--ckpt student.pt] [--w-dz 0.5 --w-ad 0.5]
import argparse, copy, os, random, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, CKPT, ARENA_DIR, PERFECTDOU  # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO)]
import arena
import features as F
from gen_data import Recorder


class V:
    def __init__(self, real, cands):
        self._real = real
        self.legal_actions = cands
    def __getattr__(self, n):
        return getattr(self._real, n)


def zs(x):
    m = x.mean()
    s = x.std()
    return (x - m) / (s + 1e-6)


class Ensemble:
    """老师们的打分，取 z-score 加权平均（消除分数量纲差异）"""
    def __init__(self, position, w_dz, w_ad, w_pd=0.0):
        self.position = position
        self.w_dz = w_dz
        self.w_ad = w_ad
        self.w_pd = w_pd
        self.dz = arena.DouZeroAgent(position)
        self.ad = arena.AlphaDouAgent(position)
        self.pd = None
        if w_pd > 0:
            sys.path.insert(0, str(PERFECTDOU))
            from pd_scorer import PDScorer
            self.pd = PDScorer(position)

    def scores(self, infoset, cands):
        obs = arena.dz_get_obs(V(infoset, cands))
        dz = self.dz.sess.run(['values'], {self.dz.in_names[0]: obs['z_batch'],
                                          self.dz.in_names[1]: obs['x_batch']})[0][:, 0]
        o2 = self.ad.env_res._get_obs_resnet(V(arena._AlphaView(infoset), cands), self.position)
        t = self.ad.torch
        with t.no_grad():
            z = t.from_numpy(o2['z_batch']).float()
            x = t.from_numpy(o2['x_batch']).float()
            ad = self.ad.model(z, x, return_value=True)['values'].numpy()[:, 0]
        s = self.w_dz * zs(dz) + self.w_ad * zs(ad)
        if self.pd is not None:
            s = s + self.w_pd * zs(self.pd.scores(infoset, cands))
        return s


class TeacherAgent:
    def __init__(self, position, ens, rec):
        self.position = position
        self.ens = ens
        self.rec = rec

    def act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        s = self.ens.scores(infoset, cands)
        self.rec.add(infoset, cands, s)
        return cands[int(np.argmax(s))]


class StudentAgent:
    def __init__(self, position, ckpt, rec, ens):
        import torch
        from train import load_student
        self.torch = torch
        self.position = position
        self.rec = rec
        self.ens = ens
        self.use_student = True
        # ckpt 可以给多个（逗号分隔），按上线的方式做 z-score 集成，
        # 这样 DAgger 采到的是「部署策略」自己的局面，而不是单个网的局面
        self.nets = [load_student(p) for p in (ckpt.split(',') if isinstance(ckpt, str) else ckpt)]
        self.sd = self.nets[0].state_dim

    def act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        s = self.ens.scores(infoset, cands)
        self.rec.add(infoset, cands, s)
        if not self.use_student:
            return cands[int(np.argmax(s))]
        t = self.torch
        st = t.tensor([F.state_vec(infoset, hist=self.sd > F.STATE_DIM_BASE)])
        hand = F.counts(infoset.player_hand_cards)
        a32 = t.tensor([[F.action_vec(a) for a in cands]])
        a42 = t.tensor([[F.action_vec_ext(a, hand) for a in cands]])
        tot = None
        with t.no_grad():
            for net in self.nets:
                ac = a42 if net.act_dim > F.ACT_DIM_BASE else a32
                so = net(st, ac)[0].numpy()
                so = (so - so.mean()) / (so.std() + 1e-6)
                tot = so if tot is None else tot + so
        return cands[int(np.argmax(tot))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['self', 'dagger'], default='self')
    ap.add_argument('--deals', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--ckpt', default=str(CKPT / 'v8_192.pt'))
    ap.add_argument('--w-dz', type=float, default=0.5)
    ap.add_argument('--w-ad', type=float, default=0.5)
    ap.add_argument('--w-pd', type=float, default=0.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rec = Recorder()
    ens = {p: Ensemble(p, args.w_dz, args.w_ad, args.w_pd) for p in arena.POS}
    rng = random.Random(args.seed)
    if args.mode == 'self':
        agents = {p: TeacherAgent(p, ens[p], rec) for p in arena.POS}
    else:
        agents = {p: StudentAgent(p, args.ckpt, rec, ens[p]) for p in arena.POS}
    t0 = time.time()
    for i in range(args.deals):
        env = arena.GameEnv(agents)
        env.card_play_init(copy.deepcopy(arena.make_deal(rng)))
        s = 0
        while not env.game_over:
            env.step(); s += 1
            if s > 800: raise RuntimeError('卡住')
        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print('deal %d/%d %.0fs 剩 %.0fs' % (i + 1, args.deals, dt, dt / (i + 1) * (args.deals - i - 1)), flush=True)
    ten = rec.tensor()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    np.savez_compressed(args.out, **ten)
    print('samples=%d pairs=%d %.1fs' % (len(ten['state']), len(ten['score']), time.time() - t0))


if __name__ == '__main__':
    main()
