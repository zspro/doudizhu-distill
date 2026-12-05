"""用 AlphaDou 自对弈产生蒸馏数据。

关键取舍：**不收全量合法动作**。
地主开局的合法动作有两万多个（顺子/飞机的拆法组合爆炸），词典笔上不可能逐个打分。
这里按 (牌型, 主牌点数, 张数) 分桶，每桶只留「垫牌最小」的那一手：
  * 动作数降到几十个，老师的推理成本也同步下降
  * 桶内换哪张垫牌本来就是规则该决定的事，不值得让网络去学
老师只在这批候选上打分，学生也只在同一批候选上打分，训练和推理因此不会错位。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from paths import REPO, DATA, ARENA_DIR             # noqa: E402
sys.path.insert(0, str(ARENA_DIR))
sys.path.insert(0, str(REPO))

import arena                                    # noqa: E402
import features as F                            # noqa: E402


class Recorder:
    """把每一步的 (状态, 候选动作, 老师打分) 记下来。"""

    def __init__(self):
        self.states = []
        self.counts = []
        self.types = []
        self.ranks = []
        self.offs = [0]
        self.scores = []
        self.teacher_choice = []

    def add(self, infoset, cands, scores):
        self.states.append(np.asarray(F.state_vec(infoset), dtype=np.float16))
        for c in cands:
            cnt = F.counts(c)
            t, r = F.move_type(list(c))
            self.counts.append(cnt)
            self.types.append(t)
            self.ranks.append(r)
        self.offs.append(len(self.counts))
        self.scores.append(np.asarray(scores, dtype=np.float16))

    def tensor(self):
        return dict(
            state=np.stack(self.states) if self.states else np.zeros((0, F.STATE_DIM), np.float16),
            cnt=np.asarray(self.counts, dtype=np.uint8).reshape(-1, F.NR),
            typ=np.asarray(self.types, dtype=np.uint8),
            rank=np.asarray(self.ranks, dtype=np.uint8),
            off=np.asarray(self.offs, dtype=np.int64),
            score=np.concatenate(self.scores) if self.scores else np.zeros(0, np.float16),
        )


class RecordingAgent(arena.AlphaDouAgent):
    """继承老师，把每一步的候选打分抄一份。"""

    def __init__(self, position, recorder):
        arena.AlphaDouAgent.__init__(self, position)
        self.recorder = recorder

    def _act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        # 老师只能在这批候选里挑，保证训练目标和推理时完全一致
        view = arena._AlphaView(infoset)
        view.legal_actions = cands
        obs = self.env_res._get_obs_resnet(view, self.position)
        z = self.torch.from_numpy(obs['z_batch']).float()
        x = self.torch.from_numpy(obs['x_batch']).float()
        with self.torch.no_grad():
            out = self.model(z, x, return_value=True)['values'].reshape(-1)
        self.recorder.add(infoset, cands, out.numpy())
        return cands[int(self.torch.argmax(out).item())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=4000)
    ap.add_argument('--deals', type=int, default=0, help='0 表示 games/2')
    ap.add_argument('--seed', type=int, default=20261029)
    ap.add_argument('--out', default=str(DATA / 'teacher.npz'))
    args = ap.parse_args()

    n_deals = args.deals or max(1, args.games // 2)
    rng = __import__('random').Random(args.seed)
    rec = Recorder()

    agents = {p: RecordingAgent(p, rec) for p in arena.POS}
    players = {p: agents[p] for p in arena.POS}

    t0 = time.time()
    decisions = 0
    for i in range(n_deals):
        deal = arena.make_deal(rng)
        env = arena.GameEnv(players)
        env.card_play_init(__import__('copy').deepcopy(deal))
        steps = 0
        while not env.game_over:
            env.step()
            steps += 1
            if steps > 800:
                raise RuntimeError('对局没有结束')
        decisions += steps
        if (i + 1) % 50 == 0:
            dt = time.time() - t0
            print('牌 %d/%d  决策 %d  已用 %.0fs  预计剩 %.0fs'
                  % (i + 1, n_deals, decisions, dt, dt / (i + 1) * (n_deals - i - 1)),
                  flush=True)
        # 记录器是跨局累积的，这里不重置；一局一副牌，状态本身就带得动
    ten = rec.tensor()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, **ten)
    print('samples=%d pairs=%d  %.1fs  -> %s'
          % (len(ten['state']), len(ten['score']), time.time() - t0, args.out))


if __name__ == '__main__':
    main()
