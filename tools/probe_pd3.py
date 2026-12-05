import sys, copy, random, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, ARENA_DIR                   # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO)]
import numpy as np
import arena, features as F
import perfectdou.evaluation.perfectdou_agent as PA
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
            print('n_out', lo.shape, 'n_cands', len(cands))
            hand = enc['current_hand']
            acts = enc['actions']
            print('hand', hand, 'len(actions)', len(acts), acts[:5])
            hit = {}
            for i in range(lo.shape[0]):
                if not np.isfinite(lo[i]):
                    continue
                d = _decode_action(i, hand, acts)
                cards = [] if d == 'pass' else [M2[c] for c in d]
                hit[i] = tuple(sorted(cards))
            print('finite ids', len(hit))
            cand_set = set(tuple(sorted(c)) for c in cands)
            matched = [i for i, t in hit.items() if t in cand_set]
            print('matched ids', len(matched), 'of cands', len(cand_set))
            print('sample decode(0..3)', [hit.get(i) for i in range(4)])
            print('cands[:4]', [tuple(sorted(c)) for c in cands[:4]])
            best = int(np.argmax(lo))
            print('argmax id', best, 'decoded', hit.get(best), 'logit', round(float(lo[best]), 3))
            print('in cands?', hit.get(best) in cand_set)
        return self.inner.act(infoset)


agents = {p: Probe(p) for p in arena.POS}
rng = random.Random(7)
env = arena.GameEnv(agents)
env.card_play_init(copy.deepcopy(arena.make_deal(rng)))
while not env.game_over:
    env.step()
