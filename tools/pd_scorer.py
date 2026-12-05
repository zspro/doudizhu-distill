# PerfectDou 作为第三位打分老师（只能在 dzarena:py37 容器里跑）
# id 空间：0..511 是通用牌型模板，606..619 是炸弹/火箭，620 是 pass；
# 512..605 是随牌生成的带牌组合（我们的候选用不到），解码会抛 IndexError，跳过即可。
# 注意：encode 会按相对路径读 card_type.json 和 ./libCalculateLeftHands.so，
# 所以打分期间要把 cwd 切到 PerfectDou 根目录。
import contextlib
import os

import numpy as np

PD_ROOT = os.environ.get('PERFECTDOU_HOME', '/home/PerfectDou')

CH = {3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: 'T',
      11: 'J', 12: 'Q', 13: 'K', 14: 'A', 17: '2', 20: 'B', 30: 'R'}


@contextlib.contextmanager
def at_pd_root():
    old = os.getcwd()
    os.chdir(PD_ROOT)
    try:
        yield
    finally:
        os.chdir(old)


class V:
    def __init__(self, real, cands):
        self._real = real
        self.legal_actions = cands

    def __getattr__(self, n):
        return getattr(self._real, n)


class PDScorer:
    def __init__(self, position):
        self.position = position
        with at_pd_root():                                     # .so 是按相对路径 dlopen 的
            from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent as PDInner
            from perfectdou.env.encode import encode_obs_landlord
            self.inner = PDInner(position)
            self._enc_l = encode_obs_landlord

    def scores(self, infoset, cands):
        from perfectdou.env.encode import encode_obs_peasant, _decode_action
        v = V(infoset, cands)
        with at_pd_root():
            enc = (self._enc_l(v) if self.position == 'landlord'
                   else encode_obs_peasant(v))
            hand, acts = enc['current_hand'], enc['actions']
            rev = {}
            for j in range(621):
                try:
                    s = str(_decode_action(j, hand, acts))
                except Exception:
                    continue
                rev.setdefault(s, j)
            x = np.concatenate([enc['x_no_action'].flatten(),
                                enc['legal_actions_arr'].flatten()]).reshape(1, -1)
            nm = self.inner.model.get_inputs()[0].name
            lo = self.inner.model.run(['action_logit'], {nm: x})[0].flatten()
        out = np.empty(len(cands), dtype=np.float64)
        for i, c in enumerate(cands):
            rs = [int(r) for r in c]
            s = 'pass' if not rs else ''.join(CH[r] for r in sorted(rs))
            j = rev.get(s)
            out[i] = float(lo[j]) if j is not None else -1e30
        return out
