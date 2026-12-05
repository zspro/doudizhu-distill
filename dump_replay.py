"""整局重放对拍：Python 打一局，把每一步的「参考值」记下来；JS 端用同一副牌和同一套
规则重放，逐步对比 状态向量 / 候选集合 / 每个候选的打分 / 最终选择。

只比最终选择太粗——一旦不一致，不知道是编码错了、候选生成错了还是前向错了。
所以每步都存 sv（116 维）、cands（候选的牌面列表）、scores（模型原始 logits）。

牌的表示：douzero 用点数当牌（同点数不区分花色），笔上用 id = 点数*4 + 花色。
落盘时统一转成笔上的 id，让 JS 端能直接喂 rules.js。
"""
import copy
import json
import random
import sys

from paths import REPO, DATA, CKPT, ARENA_DIR       # noqa: E402
sys.path[:0] = [str(ARENA_DIR), str(REPO)]
import arena
import features as F
import torch

CKPT_PATH = sys.argv[1] if len(sys.argv) > 1 else str(CKPT / 'student.pt')
OUT = sys.argv[2] if len(sys.argv) > 2 else str(DATA / 'replay.json')
GAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 24


def student_class():
    """按文件路径加载 train.py 里的 Student。

    不能直接 `from train import ...`：sys.path 上有别的同名模块（douzero 里也有个
    train），会随机命中哪个，之前就是这么炸的。
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location('distill_train', str(REPO / 'train.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Student


def to_ids(cards):
    """点数列 -> 笔上的 id 列表。同一组牌里同点数按出现顺序分配花色；
    规则只关心点数，花色随便给，但必须稳定。"""
    used = {}
    out = []
    for r in cards:
        s = used.get(r, 0)
        used[r] = s + 1
        out.append(r * 4 + (s if s < 4 else 3))
    return out


class LoggingAgent(arena.BaseAgent):
    """和 arena.StudentAgent 完全一样的算法，额外把中间量记下来。"""
    kind = 'student'

    def __init__(self, position, log):
        arena.BaseAgent.__init__(self, position)
        self.model = student_class()(0, 0, 0) if False else None
        import importlib.util as _u
        spec = _u.spec_from_file_location('distill_train2', str(REPO / 'train.py'))
        mod = _u.module_from_spec(spec); spec.loader.exec_module(mod)
        self.model = mod.load_student(CKPT_PATH)
        self.sd = self.model.state_dim
        self.log = log

    def _act(self, infoset):
        cands = F.canonical(infoset.legal_actions)
        sv = F.state_vec(infoset, hist=self.sd > F.STATE_DIM_BASE)
        st = torch.tensor([sv])
        # 42 维动作模型（act-ext）：候选编码要拼上「出完后残余手牌」的结构特征
        if self.model.act_dim > F.ACT_DIM_BASE:
            hand = F.counts(list(infoset.player_hand_cards))
            vecs = [F.action_vec_ext(a, hand) for a in cands]
        else:
            vecs = [F.action_vec(a) for a in cands]
        av = torch.stack([torch.tensor(v) for v in vecs]).unsqueeze(0)
        with torch.no_grad():
            out = self.model(st, av)[0]
        scores = [float(x) for x in out.tolist()]
        pick = int(out.argmax().item())
        self.log.append({
            'pos': infoset.player_position,
            'hand': to_ids(list(infoset.player_hand_cards)),
            'unseen': to_ids(list(infoset.other_hand_cards)),
            'last': to_ids(list(infoset.last_move)),
            'sv': [float(x) for x in sv],
            'left': dict(infoset.num_cards_left_dict),
            'bombs': int(infoset.bomb_num),
            'played': {k: to_ids(list(v)) for k, v in infoset.played_cards.items()},
            'cands': [to_ids(list(a)) for a in cands],
            'scores': scores,
            'pick': pick,
            'cards': to_ids(list(cands[pick])),
        })
        return cands[pick]


def main():
    torch.set_grad_enabled(False)
    rng = random.Random(4242)
    games = []
    total = 0
    for g in range(GAMES):
        log = []
        players = {p: LoggingAgent(p, log) for p in arena.POS}
        env = arena.GameEnv(players)
        deal = arena.make_deal(rng)
        snapshot = copy.deepcopy(deal)     # card_play_init 会就地吃掉 deal 里的牌
        env.card_play_init(deal)
        guard = 0
        while not env.game_over:
            env.step()
            guard += 1
            if guard > 400:
                raise RuntimeError('对局没结束')
        winner = 'landlord' if log[-1]['pos'] == 'landlord' else 'farmer'
        games.append({
            'hands': {p: to_ids(sorted(snapshot[p])) for p in F.ORDER},
            'bottom': to_ids(sorted(snapshot['three_landlord_cards'])),
            'steps': log,
            'winner': winner,
        })
        total += len(log)
        print('  对局 %2d：%3d 步，%s 胜' % (g, len(log), winner), flush=True)

    json.dump(games, open(OUT, 'w'))
    print('对局 %d，总步数 %d -> %s' % (len(games), total, OUT), flush=True)


if __name__ == '__main__':
    main()
