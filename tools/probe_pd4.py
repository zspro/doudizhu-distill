import sys, copy, random, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, ARENA_DIR                   # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO)]
import numpy as np
import arena, features as F
from perfectdou.env.encode import encode_obs_landlord, encode_obs_peasant, _decode_action

M2 = {'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'T':10,'J':11,'Q':12,'K':13,'A':14,'2':17,'B':20,'R':30}
DONE = {}

class V:
    def __init__(self, real, cands):
        self._real = real
        self.legal_actions = cands
    def __getattr__(self, n):
        return getattr(self._real, n)


class Probe(arena.PerfectDouAgent):
    def _act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        v = V(infoset, cands)
        enc = encode_obs_landlord(v) if self.position == 'landlord' else encode_obs_peasant(v)
        if not DONE:
            DONE['1'] = 1
            x = np.concatenate([enc['x_no_action'].flatten(), enc['legal_actions_arr'].flatten()]).reshape(1, -1)
            nm = self.inner.model.get_inputs()[0].name
            lo = self.inner.model.run(['action_logit'], {nm: x})[0].flatten()
            fin = np.where(np.isfinite(lo))[0]
            print('n_out', lo.shape, 'n_cands', len(cands), 'finite', len(fin), 'finite range', fin[:3], fin[-3:])
            print('logits[0:n]', np.round(lo[:len(cands)], 3))
            best = int(np.argmax(lo))
            print('argmax', best, 'of', len(cands))
            acts = enc['actions']
            d = _decode_action(best, enc['current_hand'], acts)
            cards = [] if d == 'pass' else [M2[c] for c in d]
            print('decoded', sorted(cards), 'cand[best]', sorted(cands[best]) if best < len(cands) else None)
        return self.inner.act(infoset)


agents = {p: Probe(p) for p in arena.POS}
rng = random.Random(7)
env = arena.GameEnv(agents)
env.card_play_init(copy.deepcopy(arena.make_deal(rng)))
while not env.game_over:
    env.step()
print('ok')
