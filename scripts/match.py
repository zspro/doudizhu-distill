"""DouZero（公开权重）vs 规则 AI 的对战测试。

协议（与 DouZero 论文的评测方式一致）：
  A 组：地主 = DouZero，两个农民 = 规则 AI   → 看 DouZero 当地主能不能赢
  B 组：地主 = 规则 AI，两个农民 = DouZero   → 看 DouZero 当农民能不能赢
同一副牌打两遍，座位互换，运气因素被抵消。

用法：
  python3 match.py --games 100          # 100 副牌 = 200 局
  python3 match.py --games 20 --verbose
"""
import argparse
import copy
import os
import pickle
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get('DOUZERO_HOME', '/home/DouZero'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from douzero.env.game import GameEnv
from douzero.env.env import get_obs          # noqa: E402
import onnxruntime as ort                     # noqa: E402

from rule_agent import RuleAgent              # noqa: E402

DECK = []
for i in range(3, 15):
    DECK.extend([i] * 4)
DECK.extend([17] * 4)
DECK.extend([20, 30])

POSITIONS = ['landlord', 'landlord_up', 'landlord_down']

CKPT_DIR = '/tmp/onnx_ckpt'


def download_weights():
    """把三个 ONNX 权重下到本地（一次性）。"""
    import urllib.request
    os.makedirs(CKPT_DIR, exist_ok=True)
    base = 'https://huggingface.co/palemoky/douzero-baselines/resolve/main/models_onnx/douzero_WP/'
    for pos in POSITIONS:
        path = os.path.join(CKPT_DIR, pos + '.onnx')
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            continue
        print('downloading', pos, flush=True)
        urllib.request.urlretrieve(base + pos + '.onnx', path)


def make_agent(kind, position):
    if kind == 'douzero':
        return OnnxAgent(position)
    if kind == 'rlcard':
        from douzero.evaluation.rlcard_agent import RLCardAgent
        return RLCardAgent(position)
    return RuleAgent(position)


class OnnxAgent:
    """DouZero 的推理封装：一次前向给所有合法动作打分，取最大。"""

    def __init__(self, position):
        path = os.path.join(CKPT_DIR, position + '.onnx')
        self.sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        self.name = 'douzero'

    def act(self, infoset):
        if len(infoset.legal_actions) == 1:
            return infoset.legal_actions[0]
        obs = get_obs(infoset)
        z = np.asarray(obs['z_batch'], dtype=np.float32)
        x = np.asarray(obs['x_batch'], dtype=np.float32)
        values = self.sess.run(['values'], {'z': z, 'x': x})[0]
        idx = int(np.argmax(values.reshape(-1)))
        return infoset.legal_actions[idx]


def make_deal(rng):
    deck = DECK.copy()
    rng.shuffle(deck)
    data = {
        'landlord': deck[:20],
        'landlord_up': deck[20:37],
        'landlord_down': deck[37:54],
        'three_landlord_cards': deck[17:20],
    }
    for k in data:
        data[k].sort()
    return data


def play(deal, landlord_agent, farmer_agent_cls, rng_seed=None):
    """landlord_agent 坐地主，两个农民都用 farmer_agent_cls。返回赢家位置。"""
    players = {
        'landlord': landlord_agent,
        'landlord_up': farmer_agent_cls('landlord_up'),
        'landlord_down': farmer_agent_cls('landlord_down'),
    }
    env = GameEnv(players)
    # 必须深拷贝：card_play_init 直接把这几副牌塞进 info_set，
    # 随后 update_acting_player_hand_cards 会原地 remove，跑完一局牌就少光了
    env.card_play_init(copy.deepcopy(deal))
    guard = 0
    while not env.game_over:
        env.step()
        guard += 1
        if guard > 500:
            raise RuntimeError('对局没有结束，可能死循环')
    return env.get_winner()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--games', type=int, default=50, help='牌副数（每副打两局）')
    ap.add_argument('--seed', type=int, default=20261029)
    ap.add_argument('--baseline', choices=['rule', 'rlcard'], default='rule',
                    help='对手用哪个规则 AI：rule=本仓贪心版，rlcard=开源规则机器人')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()

    download_weights()

    rng = random.Random(args.seed)
    deals = [make_deal(rng) for _ in range(args.games)]

    dz_as_landlord = 0     # A 组：DouZero 地主赢
    dz_as_farmer = 0       # B 组：DouZero 农民赢
    t0 = time.time()

    for i, deal in enumerate(deals):
        # A 组：DouZero 地主
        w = play(deal, make_agent('douzero', 'landlord'), lambda pos: make_agent(args.baseline, pos))
        if w == 'landlord':
            dz_as_landlord += 1
        # B 组：DouZero 农民（地主换规则 AI）
        w2 = play(deal, make_agent(args.baseline, 'landlord'), lambda pos: make_agent('douzero', pos))
        if w2 != 'landlord':
            dz_as_farmer += 1
        if args.verbose:
            print(f'#{i+1} A={"DZ" if w=="landlord" else "RULE"} '
                  f'B={"DZ" if w2!="landlord" else "RULE"}', flush=True)

    n = args.games
    total_dz = dz_as_landlord + dz_as_farmer
    print()
    print(f'牌副 {n}（共 {2*n} 局），耗时 {time.time()-t0:.1f}s')
    print(f'A 组  地主=DouZero ，农民={args.baseline}：DouZero 胜 {dz_as_landlord}/{n} = {dz_as_landlord/n:.1%}')
    print(f'B 组  地主={args.baseline}    ，农民=DouZero：DouZero 胜 {dz_as_farmer}/{n} = {dz_as_farmer/n:.1%}')
    print(f'总计  DouZero 胜 {total_dz}/{2*n} = {total_dz/(2*n):.1%}')


if __name__ == '__main__':
    main()
