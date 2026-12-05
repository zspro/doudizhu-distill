"""把两两胜率拟合成单一强度序列（Bradley-Terry，MM 迭代）。"""
import glob
import json
import math
import os

main = []
for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'res', '*.json')):
    s = json.load(open(f))['summary']
    if s['deals'] == 1200 and s['errors'] == 0:
        main.append(s)

players = sorted({s['a'] for s in main} | {s['b'] for s in main})
games = []
for s in main:
    aw = s['a_landlord_wins'] + s['a_farmer_wins']
    games.append((s['a'], s['b'], aw, s['games'] - aw))

gamma = {p: 1.0 for p in players}
for _ in range(2000):
    new = {}
    for p in players:
        num = den = 0.0
        for a, b, wa, wb in games:
            n = wa + wb
            if p == a:
                num += wa
                den += n / (gamma[a] + gamma[b])
            elif p == b:
                num += wb
                den += n / (gamma[a] + gamma[b])
        new[p] = num / den if den else gamma[p]
    g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
    gamma = {k: v / g for k, v in new.items()}

ref = gamma['rule']
print('%-12s %8s %10s' % ('模型', '强度', '相对rule(Elo)'))
for p in sorted(players, key=lambda x: -gamma[x]):
    print('%-12s %8.3f %10.0f' % (p, gamma[p], 400 * math.log(gamma[p] / ref) / math.log(10)))
