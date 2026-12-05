"""统一的斗地主模型评测场地。

之前三组对比是在各自的仓库里跑的（AlphaDou 用它改过的环境、PerfectDou 用它自带的环境），
严格说不可横比。这里让三个模型坐在同一张桌子上：

  * 环境：DouZero 的 GameEnv（三人里最基础的一份，card_play 规则）
  * 牌编码：三家都是 3..14/17/20/30，完全一致
  * 各自的特征编码仍用自家实现（ResNet 用 env_res，PerfectDou 用 encode.so）
  * 协议：同一副牌打两局、座位互换，抵消发牌运气

用法（在 py3.7 容器里跑，PerfectDou 的 .so 需要）：
  python arena.py --a douzero --b alphadou --deals 1000 --workers 8 --out out.json
"""
import argparse
import copy
import importlib.util
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, DOUZERO, PERFECTDOU, ALPHADOU, DZ_CKPT  # noqa: E402
sys.path.insert(0, str(DOUZERO))
sys.path.insert(0, str(PERFECTDOU))

from douzero.env.game import GameEnv                     # noqa: E402
from douzero.env.env import get_obs as dz_get_obs       # noqa: E402

DECK = []
for _i in range(3, 15):
    DECK.extend([_i] * 4)
DECK.extend([17] * 4)
DECK.extend([20, 30])
POS = ['landlord', 'landlord_up', 'landlord_down']

DZ_ONNX = str(DZ_CKPT / '%s.onnx')
ALPHA_CKPT = str(ALPHADOU / 'baseline/best/%s.ckpt')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _AlphaView:
    """AlphaDou 的环境把历史记成 (position, action)，DouZero/PerfectDou 只记 action。
    这里不换环境，只给 AlphaDou 的特征编码器换一份它习惯的视图。

    注：env_res.py 里有一段从 all_handcards 抄手牌的代码，但那个变量从头到尾没被用过
    （`other_handcards_left_list` 是死代码），真正喂进网络的是 infoset.other_hand_cards，
    和 DouZero/PerfectDou 一致。已验证：清空 all_handcards 后输入张量逐位不变。
    """

    def __init__(self, infoset):
        self._real = infoset
        self.player_position = infoset.player_position
        self.card_play_action_seq = [('', a) for a in infoset.card_play_action_seq]
    def __getattr__(self, name):
        return getattr(self._real, name)


class BaseAgent:
    kind = 'base'

    def __init__(self, position):
        self.position = position
        self.decisions = 0
        self.seconds = 0.0

    def act(self, infoset):
        t0 = time.time()
        action = self._act(infoset)
        self.seconds += time.time() - t0
        self.decisions += 1
        assert action in infoset.legal_actions, '%s 出了非法牌 %r' % (self.kind, action)
        return action

    def _act(self, infoset):
        raise NotImplementedError


class DouZeroAgent(BaseAgent):
    kind = 'douzero'

    def __init__(self, position):
        BaseAgent.__init__(self, position)
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(DZ_ONNX % position, so,
                                         providers=['CPUExecutionProvider'])
        self.in_names = [i.name for i in self.sess.get_inputs()]

    def _act(self, infoset):
        import numpy as np
        obs = dz_get_obs(infoset)
        out = self.sess.run(['values'], {
            self.in_names[0]: obs['z_batch'], self.in_names[1]: obs['x_batch']})[0]
        return infoset.legal_actions[int(np.argmax(out[:, 0]))]


class AlphaDouAgent(BaseAgent):
    kind = 'alphadou'

    def __init__(self, position):
        BaseAgent.__init__(self, position)
        self.env_res = load_module('alpha_env_res', str(ALPHADOU / 'douzero/env/env_res.py'))
        self.models = load_module('alpha_models_res', str(ALPHADOU / 'douzero/dmc/models_res.py'))
        import torch
        self.torch = torch
        model = self.models.model_dict_resnet[position]()
        sd = model.state_dict()
        ckpt = torch.load(ALPHA_CKPT % position, map_location='cpu')
        sd.update({k: v for k, v in ckpt.items() if k in sd})
        model.load_state_dict(sd)
        model.eval()
        self.model = model

    def _act(self, infoset):
        obs = self.env_res._get_obs_resnet(_AlphaView(infoset), self.position)
        z = self.torch.from_numpy(obs['z_batch']).float()
        x = self.torch.from_numpy(obs['x_batch']).float()
        with self.torch.no_grad():
            out = self.model(z, x, return_value=True)['values']
        return infoset.legal_actions[int(self.torch.argmax(out).item())]


class PerfectDouAgent(BaseAgent):
    kind = 'perfectdou'

    def __init__(self, position):
        BaseAgent.__init__(self, position)
        # perfectdou 的 encode .so / card_type.json 都按相对路径加载，
        # 必须 cd 到 PerfectDou 根目录再 import（打分调用同理，见 _act）
        self._old_cwd = os.getcwd()
        os.chdir(PERFECTDOU)
        try:
            from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent as _P
            self.inner = _P(position)
        finally:
            os.chdir(self._old_cwd)

    def _act(self, infoset):
        os.chdir(PERFECTDOU)
        try:
            return self.inner.act(infoset)
        finally:
            os.chdir(self._old_cwd)


class StudentAgent(BaseAgent):
    """蒸馏出来的小网络，直接在这张桌子上和老师们对打。"""
    kind = 'student'
    # 学生 ckpt 用环境变量切换（对打不同版本的学生模型时不用改代码）；
    # student2 身份允许两个不同学生同场对打（round-robin 横评用）
    DEFAULT_CKPT = str(REPO / 'ckpt/student.pt')
    ENV = 'DD_STUDENT_CKPT'

    def __init__(self, position):
        BaseAgent.__init__(self, position)
        import torch
        sys.path.insert(0, str(REPO))
        import features as F
        from train import load_student, action_features
        self.F = F
        self.torch = torch
        self.model = load_student(os.environ.get(self.ENV, self.DEFAULT_CKPT))
        self.sd = self.model.state_dim
        self._af = action_features

    def _act(self, infoset):
        torch = self.torch
        cands = self.F.canonical(infoset.legal_actions)
        st = torch.tensor([self.F.state_vec(infoset, hist=self.sd > self.F.STATE_DIM_BASE)])
        # 42 维动作模型（act-ext）：候选编码要拼上「出完后残余手牌」的结构特征
        if self.model.act_dim > self.F.ACT_DIM_BASE:
            hand = self.F.counts(list(infoset.player_hand_cards))
            vecs = [self.F.action_vec_ext(a, hand) for a in cands]
        else:
            vecs = [self.F.action_vec(a) for a in cands]
        act = torch.stack([torch.tensor(v) for v in vecs]).unsqueeze(0)
        with torch.no_grad():
            out = self.model(st, act)[0]
        return cands[int(out.argmax().item())]


class StudentAgent2(StudentAgent):
    """第二个学生身份：读 DD_STUDENT_CKPT2，用于两个学生同场对打。"""
    kind = 'student2'
    ENV = 'DD_STUDENT_CKPT2'


class RuleAgent(BaseAgent):
    kind = 'rule'

    def __init__(self, position):
        BaseAgent.__init__(self, position)
        self.inner = load_module('rule_agent_mod', str(REPO / 'scripts/rule_agent.py')).RuleAgent(position)

    def _act(self, infoset):
        return self.inner.act(infoset)


class RandomAgent(BaseAgent):
    """基线：在合法动作里均匀乱选，用来标定「乱打」到底能得几分。"""
    kind = 'random'

    def __init__(self, position):
        BaseAgent.__init__(self, position)
        import random
        self.rng = random.Random(hash(position) & 0xffff)

    def _act(self, infoset):
        return self.rng.choice(infoset.legal_actions)


def make_agent(kind, position):
    if kind == 'douzero':
        return DouZeroAgent(position)
    if kind == 'alphadou':
        return AlphaDouAgent(position)
    if kind == 'perfectdou':
        return PerfectDouAgent(position)
    if kind == 'rule':
        return RuleAgent(position)
    if kind == 'student':
        return StudentAgent(position)
    if kind == 'student2':
        return StudentAgent2(position)
    if kind == 'random':
        return RandomAgent(position)
    raise ValueError('未知 agent: %s' % kind)


def make_deal(rng):
    deck = DECK.copy()
    rng.shuffle(deck)
    d = {'landlord': deck[:20], 'landlord_up': deck[20:37],
         'landlord_down': deck[37:54], 'three_landlord_cards': deck[17:20]}
    for k in d:
        d[k] = sorted(d[k])
    return d


def play(deal, landlord_kind, farmer_kind, cache):
    players = {}
    for p in POS:
        kind = landlord_kind if p == 'landlord' else farmer_kind
        players[p] = cache[(kind, p)]
    env = GameEnv(players)
    env.card_play_init(copy.deepcopy(deal))
    steps = 0
    while not env.game_over:
        env.step()
        steps += 1
        if steps > 800:
            raise RuntimeError('对局没有结束')
    return env.get_winner(), steps, env.bomb_num


def worker_init(kind_a, kind_b, seed):
    global CACHE
    try:
        import torch
        torch.set_num_threads(1)          # 8 个进程各开多线程只会互相抢核
    except Exception:
        pass
    CACHE = {}
    for kind in (kind_a, kind_b):
        for p in POS:
            CACHE[(kind, p)] = make_agent(kind, p)


def worker_run(job):
    idx, kind_a, kind_b, deal = job
    try:
        used = {(kind, p): CACHE[(kind, p)] for kind in (kind_a, kind_b) for p in POS}
        # agent 在 worker 里是跨对局复用的，计数器必须取增量，否则会被反复累加
        d0 = {k: v.decisions for k, v in used.items()}
        t0s = {k: v.seconds for k, v in used.items()}
        t0 = time.time()
        w1, s1, b1 = play(deal, kind_a, kind_b, CACHE)
        w2, s2, b2 = play(deal, kind_b, kind_a, CACHE)
        return dict(idx=idx, a_landlord=(w1 == 'landlord'), b_landlord=(w2 == 'landlord'),
                    steps=s1 + s2, bombs=b1 + b2, secs=time.time() - t0, err=None,
                    decisions={k[0]: v.decisions - d0[k] for k, v in used.items()},
                    think={k[0]: v.seconds - t0s[k] for k, v in used.items()})
    except Exception as exc:                                # noqa: BLE001
        import traceback
        return dict(idx=idx, err='%s: %s' % (type(exc).__name__, exc),
                    tb=traceback.format_exc()[-800:])


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - r) / d, (c + r) / d)


def cluster_bootstrap(scores, rounds=4000, seed=7):
    """同一副牌的两局是相关的，按牌（cluster）重采样才能给出诚实的区间。"""
    import random as _r
    rng = _r.Random(seed)
    n = len(scores)
    if n == 0:
        return (0.0, 0.0)
    means = []
    for _ in range(rounds):
        s = 0.0
        for _ in range(n):
            s += scores[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return (means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True)
    ap.add_argument('--b', required=True)
    ap.add_argument('--deals', type=int, default=1000)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=20261029)
    ap.add_argument('--out', default='')
    ap.add_argument('--replay', default='', help='复用某个 out.json 的牌谱，保证各组对局相同')
    args = ap.parse_args()

    if args.replay and os.path.exists(args.replay):
        deals = json.load(open(args.replay))['deals']
        deals = deals[:args.deals]
    else:
        rng = random.Random(args.seed)
        deals = [make_deal(rng) for _ in range(args.deals)]

    jobs = [(i, args.a, args.b, d) for i, d in enumerate(deals)]
    t0 = time.time()
    results = []
    if args.workers <= 1:
        worker_init(args.a, args.b, args.seed)
        for job in jobs:
            results.append(worker_run(job))
    else:
        import multiprocessing as mp
        ctx = mp.get_context('fork')
        with ctx.Pool(args.workers, initializer=worker_init,
                      initargs=(args.a, args.b, args.seed)) as pool:
            for r in pool.imap_unordered(worker_run, jobs, chunksize=4):
                results.append(r)
    dt = time.time() - t0

    errs = [r for r in results if r.get('err')]
    ok = [r for r in results if not r.get('err')]
    n = len(ok)
    a_land = sum(1 for r in ok if r['a_landlord'])
    a_farm = sum(1 for r in ok if not r['b_landlord'])
    total = a_land + a_farm
    lo, hi = wilson(total, 2 * n)
    summary = dict(a=args.a, b=args.b, deals=len(deals), games=2 * n,
                   a_landlord_wins=a_land, a_farmer_wins=a_farm,
                   a_rate=total / (2 * n) if n else 0,
                   a_landlord_rate=a_land / n if n else 0,
                   a_farmer_rate=a_farm / n if n else 0,
                   ci=[lo, hi], errors=len(errs),
                   avg_steps=sum(r['steps'] for r in ok) / n if n else 0,
                   avg_bombs=sum(r['bombs'] for r in ok) / n if n else 0,
                   secs=dt, ms_per_game=dt / (2 * n) * 1000 if n else 0)
    # 按牌重采样的区间，以及「同副牌两种身份都赢 / 一胜一负」的分布
    per_deal = [((1 if r['a_landlord'] else 0) + (0 if r['b_landlord'] else 1)) / 2.0 for r in ok]
    summary['ci_cluster'] = list(cluster_bootstrap(per_deal)) if per_deal else [0.0, 0.0]
    summary['a_dominates'] = sum(1 for s in per_deal if s == 1.0)
    summary['a_swept'] = sum(1 for s in per_deal if s == 0.0)
    summary['split_deals'] = sum(1 for s in per_deal if s == 0.5)
    summary['landlord_win_rate'] = ((a_land + (n - a_farm)) / (2 * n)) if n else 0
    dec, think = {}, {}
    for r in ok:
        for k, v in r.get('decisions', {}).items():
            dec[k] = dec.get(k, 0) + v
        for k, v in r.get('think', {}).items():
            think[k] = think.get(k, 0) + v
    summary['decisions'] = dec
    summary['think_ms_per_decision'] = {k: think[k] / dec[k] * 1000 for k in dec if dec[k]}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errs:
        print('首个错误:', errs[0]['err'])
        print(errs[0].get('tb', ''))
    if args.out:
        json.dump(dict(summary=summary, deals=deals, errors=errs[:20]),
                  open(args.out, 'w'))
        print('written', args.out)


if __name__ == '__main__':
    main()
