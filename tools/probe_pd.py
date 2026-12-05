import sys, copy, random, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, ARENA_DIR                   # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO)]
import numpy as np
import arena
import features as F
import perfectdou.evaluation.perfectdou_agent as PA

orig_l = PA.encode_obs_landlord
orig_p = PA.encode_obs_peasant
done = []

def wrap(fn, tag):
    def g(infoset):
        obs = fn(infoset)
        if not done:
            done.append(1)
            print('---', tag, 'keys', list(obs.keys()))
            for k, v in obs.items():
                a = np.asarray(v)
                print('   ', k, a.shape, a.dtype, str(a.flatten()[:8]))
            print('    legal_actions', infoset.legal_actions, 'n_legal', len(infoset.legal_actions))
        return obs
    return g

PA.encode_obs_landlord = wrap(orig_l, 'landlord')
PA.encode_obs_peasant = wrap(orig_p, 'peasant')

agents = {p: arena.PerfectDouAgent(p) for p in arena.POS}
rng = random.Random(7)
env = arena.GameEnv(agents)
env.card_play_init(copy.deepcopy(arena.make_deal(rng)))
while not env.game_over:
    env.step()
print('done')
