import sys, copy, random, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, ARENA_DIR                   # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO)]
import numpy as np
import arena, features as F
import perfectdou.evaluation.perfectdou_agent as PA
from perfectdou.env.encode import encode_obs_landlord, encode_obs_peasant

CAP = {}

class V:
    def __init__(self, real, cands):
        self._real = real
        self.legal_actions = cands
    def __getattr__(self, n):
        return getattr(self._real, n)


class Probe(arena.PerfectDouAgent):
    def _act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        v = V(arena._AlphaView(infoset), cands) if False else V(infoset, cands)
        enc = encode_obs_landlord(v) if self.position == 'landlord' else encode_obs_peasant(v)
        if 'shape' not in CAP:
            x = np.concatenate([enc['x_no_action'].flatten(), enc['legal_actions_arr'].flatten()]).reshape(1, -1)
            nm = self.inner.model.get_inputs()[0].name
            out = self.inner.model.run(['action_logit'], {nm: x})[0]
            CAP['shape'] = out.shape
            CAP['n'] = len(cands)
            CAP['arr'] = enc['legal_actions_arr'].shape
            print('logits', out.shape, 'cands', len(cands), 'legal_actions_arr', enc['legal_actions_arr'].shape)
            print('row0 nonzero', int((enc['legal_actions_arr'][0] != 0).sum()),
                  'rowlast nonzero', int((enc['legal_actions_arr'][-1] != 0).sum()))
            print('logit first10', np.round(out.flatten()[:10], 3))
            print('pad logits tail', np.round(out.flatten()[-5:], 3))
        return self.inner.act(infoset)


agents = {p: Probe(p) for p in arena.POS}
rng = random.Random(7)
env = arena.GameEnv(agents)
env.card_play_init(copy.deepcopy(arena.make_deal(rng)))
while not env.game_over:
    env.step()
print('ok', CAP)
