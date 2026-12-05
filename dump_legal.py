
import json, random, sys
from paths import REPO, DATA, ARENA_DIR, DOUZERO    # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO), str(DOUZERO)]
import arena, features as F

rng = random.Random(2024)
cases = []
POS = ['landlord', 'landlord_down', 'landlord_up']

class Rnd:
    def __init__(self, pos):
        self.pos = pos
    def act(self, infoset):
        return rng.choice(infoset.legal_actions)

for d in range(160):
    players = {p: Rnd(p) for p in POS}
    env = arena.GameEnv(players)
    env.card_play_init(arena.make_deal(rng))
    g = 0
    while not env.game_over:
        infoset = env.game_infoset
        hand = list(infoset.player_hand_cards)
        last = list(infoset.last_move)
        legal = list(infoset.legal_actions)
        canon = F.canonical(legal)
        keys = sorted({(F.move_type(a)[0], F.move_type(a)[1], len(a)) for a in canon})
        cases.append({
            'hand': sorted(hand),
            'last': sorted(last),
            'keys': [list(k) for k in keys],
            'n_canon': len(canon),
            'n_legal': len(legal),
            'pos': infoset.player_position,
        })
        env.step()
        g += 1
        if g > 800:
            break

json.dump(cases, open(str(DATA / 'legal_cases.json'), 'w'))
print('cases', len(cases), 'avg legal %.1f' % (sum(c['n_legal'] for c in cases)/len(cases)),
      'avg canon %.1f' % (sum(c['n_canon'] for c in cases)/len(cases)))
