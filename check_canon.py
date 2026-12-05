"""验证「候选集收窄」有没有损失棋力。

同一副牌打两局、座位互换：
  A 组：候选集版 AlphaDou 当地主 vs 全量合法动作版当农民
  B 组：反过来
如果候选集真的无损，总胜率应该贴近 50%。
"""
import copy
import random
import sys

from paths import REPO, ARENA_DIR, PERFECTDOU       # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO), str(PERFECTDOU)]
import arena                                        # noqa: E402
import features as F                                # noqa: E402



class Canon(arena.AlphaDouAgent):
    kind = 'alpha-canon'

    def _act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        if len(cands) == len(infoset.legal_actions):
            return arena.AlphaDouAgent._act(self, infoset)
        view = arena._AlphaView(infoset)
        view.legal_actions = cands
        obs = self.env_res._get_obs_resnet(view, self.position)
        z = self.torch.from_numpy(obs['z_batch']).float()
        x = self.torch.from_numpy(obs['x_batch']).float()
        with self.torch.no_grad():
            out = self.model(z, x, return_value=True)['values'].reshape(-1)
        return cands[int(self.torch.argmax(out).item())]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 600
    rng = random.Random(4242)
    canon = {p: Canon(p) for p in arena.POS}
    full = {p: arena.AlphaDouAgent(p) for p in arena.POS}
    a = b = 0
    side1 = {'landlord': 'C', 'landlord_up': 'F', 'landlord_down': 'F'}
    side2 = {'landlord': 'F', 'landlord_up': 'C', 'landlord_down': 'C'}

    def build(spec):
        return {p: (canon if spec[p] == 'C' else full)[p] for p in arena.POS}

    def one(deal, spec):
        env = arena.GameEnv(build(spec))
        env.card_play_init(copy.deepcopy(deal))
        g = 0
        while not env.game_over:
            env.step()
            g += 1
            if g > 800:
                raise RuntimeError
        return env.get_winner()

    for i in range(n):
        deal = arena.make_deal(rng)
        if one(deal, side1) == 'landlord':
            a += 1
        if one(deal, side2) != 'landlord':
            b += 1
        if (i + 1) % 100 == 0:
            print(i + 1, 'canon=%.3f' % ((a + b) / (2.0 * (i + 1))), flush=True)
    print('候选集版 AlphaDou 胜率 %d/%d = %.1f%%' % (a + b, 2 * n, (a + b) / (2.0 * n) * 100))


if __name__ == '__main__':
    main()
