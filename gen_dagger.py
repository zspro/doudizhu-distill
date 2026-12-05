"""DAgger：让学生自己走，老师给学生的局面打分。

纯行为克隆的死穴是复合误差——学生在老师的局面上只有五成多一致率，一旦自己走起来就会
漂到老师没见过的局面，越走越偏。DAgger 就是专门治这个：把学生踩过的坑补上标签。

做法：每个座位按 --student-seats 决定由学生还是老师出牌，但**无论谁出牌**，
老师都会给当前局面的候选打分并记录。
"""
import argparse
import copy
import os
import random
import sys
import time

import numpy as np

from paths import REPO, DATA, CKPT, ARENA_DIR, PERFECTDOU  # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO), str(PERFECTDOU)]
import arena                                        # noqa: E402
import features as F                                # noqa: E402
from gen_data import Recorder                       # noqa: E402


class Policy:
    """同时装着学生和老师，谁出牌由 use_student 决定，标签永远来自老师。"""

    def __init__(self, position, ckpt, recorder, use_student):
        import torch
        import arena as _a
        from train import Student
        self.torch = torch
        self.F = F
        self.position = position
        self.recorder = recorder
        self.use_student = use_student
        self.teacher = _a.AlphaDouAgent(position)
        ck = torch.load(ckpt, map_location='cpu')
        # 宽度只能从权重读：状态 116/242/126、动作 32/42 都混在这批 ckpt 里
        sd = ck['model']['se.weight'].shape[1]
        ad = ck['model']['ae.weight'].shape[1]
        self.sd = sd
        self.ad = ad
        self.student = Student(ck['h'], ck['h2'], sd, ad)
        self.student.load_state_dict(ck['model'])
        self.student.eval()

    def act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        view = arena._AlphaView(infoset)
        view.legal_actions = cands
        t = self.teacher
        obs = t.env_res._get_obs_resnet(view, self.position)
        z = t.torch.from_numpy(obs['z_batch']).float()
        x = t.torch.from_numpy(obs['x_batch']).float()
        with self.torch.no_grad():
            teacher_scores = t.model(z, x, return_value=True)['values'].reshape(-1)
        self.recorder.add(infoset, cands, teacher_scores.numpy())
        if not self.use_student:
            return cands[int(self.torch.argmax(teacher_scores).item())]
        sv = F.state_vec(infoset, hist=(self.sd == F.STATE_DIM_HIST))
        hand = F.counts(infoset.player_hand_cards)
        if self.sd not in (F.STATE_DIM_BASE, F.STATE_DIM_HIST):
            sv = list(sv) + list(F.hand_struct(hand))
        st = self.torch.tensor([sv])
        if self.ad > F.ACT_DIM_BASE:
            ac = self.torch.tensor([[F.action_vec_ext(a, hand) for a in cands]])
        else:
            ac = self.torch.tensor([[F.action_vec(a) for a in cands]])
        with self.torch.no_grad():
            so = self.student(st, ac)[0]
        return cands[int(so.argmax().item())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deals', type=int, default=600)
    ap.add_argument('--seed', type=int, default=5150)
    ap.add_argument('--ckpt', default=str(CKPT / 'student.pt'))
    ap.add_argument('--student-seats', choices=['all', 'rotate', 'none'], default='all')
    ap.add_argument('--out', default=str(DATA / 'dagger.npz'))
    args = ap.parse_args()

    rec = Recorder()
    rng = random.Random(args.seed)
    players = {}
    t0 = time.time()
    for i in range(args.deals):
        for p in arena.POS:
            if args.student_seats == 'all':
                go = True
            elif args.student_seats == 'none':
                go = False
            else:  # 交替：偶数牌学生当地主，奇数牌学生当两个农民
                go = (p == 'landlord') if i % 2 == 0 else (p != 'landlord')
            players[p] = Policy(p, args.ckpt, rec, go)
        env = arena.GameEnv(players)
        env.card_play_init(copy.deepcopy(arena.make_deal(rng)))
        g = 0
        while not env.game_over:
            env.step()
            g += 1
            if g > 800:
                raise RuntimeError('对局没有结束')
        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print('牌 %d/%d 已用 %.0fs 剩 %.0fs'
                  % (i + 1, args.deals, dt, dt / (i + 1) * (args.deals - i - 1)), flush=True)
    ten = rec.tensor()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **ten)
    print('samples=%d pairs=%d -> %s' % (len(ten['state']), len(ten['score']), args.out))


if __name__ == '__main__':
    main()
