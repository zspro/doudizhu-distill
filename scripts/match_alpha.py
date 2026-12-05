"""AlphaDou-ResNet vs DouZero-ADP 的能力对比（都用 AlphaDou 仓库里的环境和权重）。

协议与之前一致：同一副牌打两局，座位互换。
  A 组：地主 = ResNet，两个农民 = DouZero
  B 组：地主 = DouZero，两个农民 = ResNet
"""
import copy
import os
import random
import sys
import time

sys.path.insert(0, os.environ.get('ALPHADOU_HOME', '/home/AlphaDou'))

from douzero.env.game import GameEnv            # noqa: E402
from douzero.evaluation.deep_agent import DeepAgent  # noqa: E402

DECK = []
for i in range(3, 15):
    DECK.extend([i] * 4)
DECK.extend([17] * 4)
DECK.extend([20, 30])
POS = ['landlord', 'landlord_up', 'landlord_down']
BEST = os.path.join(os.environ.get('ALPHADOU_HOME', '/home/AlphaDou'), 'baseline/best/%s.ckpt')
TEST = os.path.join(os.environ.get('ALPHADOU_HOME', '/home/AlphaDou'), 'baseline/test/%s.ckpt')


def make_deal(rng):
    deck = DECK.copy()
    rng.shuffle(deck)
    # AlphaDou 的 bid_done 会把三张底牌并进地主手里，所以这里每人先给 17 张
    d = {'first': deck[20:37], 'second': deck[37:54], 'third': deck[:17],
         'three_landlord_cards': deck[17:20]}
    for k in d:
        d[k].sort()
    return d


def play(deal, landlord_is_best, best_cache, test_cache):
    players = {}
    for p in POS:
        kind = BEST if (p == 'landlord') == landlord_is_best else TEST
        cache = best_cache if kind == BEST else test_cache
        if p not in cache:
            cache[p] = DeepAgent(p, kind % p)
        players[p] = cache[p]
    env = GameEnv(players)
    # AlphaDou 的环境带叫地主阶段；这里跳过叫牌，固定 first 当地主
    env.bid_init(copy.deepcopy(deal))
    env.bid_info = [3, 0, 0]
    env.bid_step_count = 3
    env.bid_done()
    guard = 0
    while not env.game_over:
        env.step()
        guard += 1
        if guard > 500:
            raise RuntimeError('对局没有结束')
    return env.get_winner()


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = 20261029
    rng = random.Random(seed)
    best_cache, test_cache = {}, {}
    a = b = 0
    t0 = time.time()
    for i in range(n):
        deal = make_deal(rng)
        if play(deal, True, best_cache, test_cache) == 'landlord':
            a += 1
        if play(deal, False, best_cache, test_cache) != 'landlord':
            b += 1
    dt = time.time() - t0
    print(f'\n牌副 {n}（共 {2*n} 局），耗时 {dt:.1f}s（{dt/(2*n)*1000:.0f}ms/局）')
    print(f'A 组 ResNet 当地主：胜 {a}/{n} = {a/n:.1%}')
    print(f'B 组 ResNet 当农民：胜 {b}/{n} = {b/n:.1%}')
    print(f'总计 ResNet 胜 {a+b}/{2*n} = {(a+b)/(2*n):.1%}')


if __name__ == '__main__':
    main()
