"""规则 AI：只依赖 legal_actions 和局面字段，不用任何模型。

策略是贪心 + 几条常识，够做基线对比：
  1. 能一把走完就走完。
  2. 跟牌时，如果上家是队友，让牌（除非自己只剩这张能走）。
  3. 跟牌只出「刚好压得住」的最小牌，炸弹/王炸留着（对手手牌 ≤ 2 张时才动）。
  4. 首出时优先甩长牌型（顺子/连对/飞机），再出小的，最后才动炸弹。
"""
from douzero.env import move_detector as md

TYPE_BOMB = 4
TYPE_KING_BOMB = 5

# 出牌顺序：地主 → 下家 → 上家 → 地主
NEXT_POSITION = {
    'landlord': 'landlord_down',
    'landlord_down': 'landlord_up',
    'landlord_up': 'landlord',
}
PREV_POSITION = {v: k for k, v in NEXT_POSITION.items()}


def is_bomb(action):
    if not action:
        return False
    t = md.get_move_type(action)
    return t['type'] in (TYPE_BOMB, TYPE_KING_BOMB)


def move_rank(action):
    t = md.get_move_type(action)
    return t.get('rank', 0)


class RuleAgent:
    def __init__(self, position):
        self.position = position
        self.name = 'rule'

    def act(self, infoset):
        legal = infoset.legal_actions
        if len(legal) == 1:
            return legal[0]

        hand = list(infoset.player_hand_cards)
        non_pass = [a for a in legal if a]
        if not non_pass:
            # 理论上不会发生：轮到自己出牌时 legal_actions 至少有一个真出牌。
            # 真机上遇到过就说明规则侧和引擎不同步，宁可报出来也不静默 pass。
            raise RuntimeError('legal_actions 里没有可出的牌: %r' % (legal,))

        # 1) 能一把走完就走完（优先非炸弹）
        finishing = [a for a in non_pass if len(a) == len(hand)]
        if finishing:
            finishing.sort(key=lambda a: (is_bomb(a), len(a)))
            return finishing[0]

        last_move = infoset.last_move or []
        is_lead = (len(last_move) == 0)

        if is_lead:
            cand = [a for a in non_pass if not is_bomb(a)]
            if not cand:
                cand = non_pass
            # 长的先甩，同长度挑小的
            cand.sort(key=lambda a: (is_bomb(a), -len(a), move_rank(a)))
            return cand[0]

        # 跟牌：上家是谁
        prev = PREV_POSITION.get(self.position)
        # 农民之间是队友
        teammate_played = (
            prev is not None
            and prev != 'landlord'
            and self.position != 'landlord'
        )

        left = infoset.num_cards_left_dict or {}
        dangerous = min(
            [left.get(p, 99) for p in left if p != self.position] or [99]
        ) <= 2

        cand = [a for a in non_pass if not is_bomb(a)]
        if not cand:
            cand = non_pass

        if teammate_played and not dangerous:
            # 队友在场上，让他走；自己手里没有更小的必要牌
            if [] in legal:
                return []

        cand.sort(key=lambda a: (is_bomb(a), move_rank(a), len(a)))
        # 对手只剩一两张时，能压就压
        if dangerous or len(cand) == 1:
            return cand[0]

        # 平时：只有当压牌不会拆掉大牌时才跟（简单做法：跟最小的非炸弹）
        return cand[0]
