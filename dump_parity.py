"""导出若干真实局面，用来验证 JS 版编码 + 前向和 Python 逐位一致。"""
import copy
import json
import random
import sys

import numpy as np
import torch

from paths import REPO, DATA, CKPT, DOUZERO         # noqa: E402
# repo 在前：DouZero 根目录也有个 train.py（dmc 训练入口），必须保证 import train 拿到本仓库的
sys.path[:0] = [str(REPO), str(DOUZERO)]
import features as F                                # noqa: E402
from douzero.env.game import GameEnv                # noqa: E402
from train import Student                           # noqa: E402


def main():
    ck = torch.load(str(CKPT / 'student.pt'), map_location='cpu')
    model = Student(ck['h'], ck['h2'])
    model.load_state_dict(ck['model'])
    model.eval()

    cases = []
    holder = {}

    class Rec:
        def __init__(self, pos):
            self.player_position = pos

        def act(self, inf):
            if len(cases) < 60 and random.random() < 0.12:
                cands = F.canonical(inf.legal_actions)
                st = F.state_vec(inf)
                acts = [F.action_vec(a) for a in cands]
                with torch.no_grad():
                    out = model(torch.tensor([st]),
                                torch.tensor([acts]))[0].tolist()
                cases.append(dict(
                    pos=inf.player_position,
                    hand=list(inf.player_hand_cards),
                    unseen=list(inf.other_hand_cards),
                    lastMove=list(inf.last_move),
                    actionSeq=[list(a) for a in inf.card_play_action_seq],
                    left={k: v for k, v in inf.num_cards_left_dict.items()},
                    bombs=inf.bomb_num,
                    played={k: list(v) for k, v in inf.played_cards.items()},
                    cands=[list(c) for c in cands],
                    state=st, actvecs=acts, scores=out,
                ))
            return inf.legal_actions[0]

    agents = {p: Rec(p) for p in ['landlord', 'landlord_up', 'landlord_down']}
    rng = random.Random(3)
    deck0 = []
    for i in range(3, 15):
        deck0 += [i] * 4
    deck0 += [17] * 4 + [20, 30]
    for g in range(40):
        if len(cases) >= 60:
            break
        deck = deck0[:]
        rng.shuffle(deck)
        d = {'landlord': sorted(deck[:20]), 'landlord_up': sorted(deck[20:37]),
             'landlord_down': sorted(deck[37:54]),
             'three_landlord_cards': sorted(deck[17:20])}
        env = GameEnv(agents)
        env.card_play_init(copy.deepcopy(d))
        step = 0
        while not env.game_over and step < 300:
            env.step()
            step += 1
    json.dump(cases, open(str(REPO / 'js/parity_cases.json'), 'w'))
    print('导出局面 %d 个' % len(cases))


if __name__ == '__main__':
    main()
