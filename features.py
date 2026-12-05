"""学生的状态/动作编码。

Python 和 JS 两边必须逐位一致，所以这里只用整数运算和定点数，不依赖 numpy，
后面 export 时会拿随机状态和 JS 版对拍。

设计目标是「在端侧设备上能算」：
  * 状态 68 维，动作 32 维，全连接 100 的输入
  * 状态部分只过一次第一层，动作部分每个动作各过一次，省 7 倍算力
"""
import collections

RANKS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30]
IDX = {r: i for i, r in enumerate(RANKS)}
NR = len(RANKS)          # 15
NT = 16                  # 牌型 0..15

# 状态布局（顺序即内存布局，JS 端必须一致）：
#   0-14   我的手牌计数
#   15-29  未见过的牌（牌堆 - 我的手牌 - 已打出的牌）
#   30-44  上一手要压的牌
#   45-60  上一手牌型 one-hot
#   61     上一手主牌点数
#   62-64  上一手是谁打的（0 自由出牌 / 1 下家 / 2 上家）★
#   65-66  下家、上家剩几张
#   67     我是不是地主
#   68     地主剩几张
#   69     已出炸弹数
#   70     是否必须压牌
#   71-85  地主打过的牌
#   86-100 下家打过的牌
#   101-115 上家打过的牌
# 第 62 维那三位是整个设计里最关键的一处：没有它，农民会去压自己队友的牌。
STATE_DIM_BASE = NR * 3 + NT + 1 + 3 + 2 + 1 + 1 + 1 + 1 + NR * 3   # 116

# 出牌历史（v2 追加）。老师（DouZero/AlphaDou）的输入里带最近 15 手，学生只看得到
# 「上一手」——凡是需要看走势才能判断的局面（谁在控场、连续过牌、对面剩几张牌时
# 我该不该顶）学生都学不到老师那一层，这是蒸馏与老师之间补不上的一块。
# 再往前多铺几手，输入翻倍、笔上算力也跟着涨，取 6 手：够覆盖一轮半的叫牌回合。
HIST_K = 6
HIST_PER = 3 + NT + 1 + 1                          # 座位 one-hot + 牌型 + 主牌点数 + 张数
HIST_DIM = HIST_K * HIST_PER                       # 126

STATE_DIM = STATE_DIM_BASE                         # 116（线上用的就是这一版）
STATE_DIM_HIST = STATE_DIM_BASE + HIST_DIM         # 242（离线实验用，不进包里）
ACT_DIM_BASE = NR + NT + 1                         # 32
STRUCT_DIM = 10                                    # 出牌后残余手牌的结构特征（试验）
ACT_DIM_EXT = ACT_DIM_BASE + STRUCT_DIM            # 42
ACT_DIM = ACT_DIM_BASE                             # 线上用的还是 32
IN_DIM = STATE_DIM + ACT_DIM                       # 274

NEXT = {'landlord': 'landlord_down', 'landlord_down': 'landlord_up',
        'landlord_up': 'landlord'}
PREV = {v: k for k, v in NEXT.items()}


def counts(cards):
    c = [0] * NR
    for x in cards:
        if x in IDX:
            c[IDX[x]] += 1
    return c


def move_type(cards):
    """返回 (牌型编号, 主牌点数)。和 douzero.env.move_detector 的定义对齐。

    这里不做合法性校验（调用方给的一定是合法动作），只需要分类。
    """
    n = len(cards)
    if n == 0:
        return 0, 0
    cnt = collections.Counter(cards)
    if n == 1:
        return 1, cards[0]
    if n == 2:
        if cards[0] == cards[1]:
            return 2, cards[0]
        if cards == [20, 30]:
            return 5, 0
    if n == 3 and len(cnt) == 1:
        return 3, cards[0]
    if n == 4:
        if len(cnt) == 1:
            return 4, cards[0]
        if len(cnt) == 2:
            for c, k in cnt.items():
                if k == 3:
                    return 6, c
    if n == 5 and len(cnt) == 2:
        for c, k in cnt.items():
            if k == 3:
                return 7, c
    # 顺子类：先看是不是全部单张连续（A 可以算在里面，2 和王不行）
    keys = sorted(cnt)
    seq_ok = 17 not in keys and 20 not in keys and 30 not in keys
    run_all = seq_ok and all(cnt[k] == 1 for k in keys) and keys[-1] - keys[0] == len(keys) - 1
    if run_all and n >= 5:
        return 8, keys[0]
    run_pair = (seq_ok and all(cnt[k] == 2 for k in keys) and len(keys) >= 3
                and keys[-1] - keys[0] == len(keys) - 1)
    if run_pair:
        return 9, keys[0]
    triples = sorted(k for k, v in cnt.items() if v == 3)
    if (len(triples) >= 2 and triples[-1] - triples[0] == len(triples) - 1
            and 17 not in triples):
        if n == 3 * len(triples):
            return 10, triples[0]
        if n == 4 * len(triples):
            return 11, triples[0]
        if n == 5 * len(triples):
            return 12, triples[0]
    quads = [k for k, v in cnt.items() if v == 4]
    if n == 6 and len(quads) == 1:
        return 13, quads[0]
    if n == 8 and len(quads) == 1:
        return 14, quads[0]
    return 15, 0


def canonical(legal):
    """（牌型, 主牌点数, 张数）分桶，桶内只留牌面总和最小的那一手。

    地主开局有 100~200 个合法动作，收窄后通常只剩几个到几十个；
    桶内换哪张垫牌是规则问题（留大牌），不值得让网络学，JS 那边照抄这段。
    """
    best = {}
    for a in legal:
        t, r = move_type(list(a))
        key = (t, r, len(a))
        s = sum(a)
        cur = best.get(key)
        if cur is None or s < cur[0]:
            best[key] = (s, list(a))
    return [v[1] for v in best.values()]


ORDER = ['landlord', 'landlord_down', 'landlord_up']


def last_mover(infoset):
    """上一手实际是谁打的。返回 (位置, 相对编号)，相对编号 0 自由出牌 / 1 下家 / 2 上家。"""
    seq = infoset.card_play_action_seq
    who = None
    for i in range(len(seq) - 1, -1, -1):
        if len(seq[i]) > 0:
            who = ORDER[i % 3]
            break
    if who is None:
        return None, 0
    pos = infoset.player_position
    if who == NEXT[pos]:
        return who, 1
    if who == PREV[pos]:
        return who, 2
    return who, 0


def history_vec(infoset):
    """最近 HIST_K 手的状态，从最老铺到最新，不足的位置留零。

    card_play_action_seq 是整局的出牌流水（过牌是空列表），座位按 i % 3 取；
    这样「最近谁连过两手」这类节奏信息网络才看得见。
    """
    v = [0.0] * HIST_DIM
    seq = infoset.card_play_action_seq
    n = len(seq)
    start = max(0, n - HIST_K)
    pad = HIST_K - (n - start)
    for j in range(n - start):
        i = start + j
        base = (pad + j) * HIST_PER
        v[base + ORDER.index(ORDER[i % 3])] = 1.0
        cards = list(seq[i])
        t, rank = move_type(cards)
        v[base + 3 + t] = 1.0
        v[base + 3 + NT] = rank / 15.0
        v[base + 3 + NT + 1] = len(cards) / 20.0
    return v


def state_vec(infoset, hist=False):
    """116 维状态（hist=True 时追加 126 维出牌历史，共 242），全部除以常数归一化。

    历史那一段是试验：同样的数据下 242 维并不比 116 维更贴近老师，
    对打也输了 7 个点（见 2026-10-30 记录），所以默认还是 116。
    """
    v = [0.0] * (STATE_DIM_HIST if hist else STATE_DIM)
    p = 0
    hand = counts(infoset.player_hand_cards)
    for i in range(NR):
        v[p + i] = hand[i] * 0.25
    p += NR
    unseen = counts(infoset.other_hand_cards)
    for i in range(NR):
        v[p + i] = unseen[i] * 0.25
    p += NR
    last = counts(infoset.last_move)
    for i in range(NR):
        v[p + i] = last[i] * 0.25
    p += NR
    last_rel = last_mover(infoset)[1]
    t, rank = move_type(list(infoset.last_move))
    v[p + t] = 1.0
    p += NT
    v[p] = rank / 15.0
    p += 1
    v[p] = 1.0 if last_rel == 0 else 0.0
    v[p + 1] = 1.0 if last_rel == 1 else 0.0
    v[p + 2] = 1.0 if last_rel == 2 else 0.0
    p += 3
    left = infoset.num_cards_left_dict
    pos = infoset.player_position
    v[p] = left[NEXT[pos]] / 20.0
    v[p + 1] = left[PREV[pos]] / 20.0
    p += 2
    v[p] = 1.0 if pos == 'landlord' else 0.0
    p += 1
    v[p] = left['landlord'] / 20.0
    p += 1
    v[p] = min(infoset.bomb_num, 6) / 6.0
    p += 1
    v[p] = 1.0 if len(infoset.last_move) > 0 else 0.0
    p += 1
    for who in (pos, NEXT[pos], PREV[pos]):
        for i, c in enumerate(counts(infoset.played_cards[who])):
            v[p + i] = c * 0.25
        p += NR
    if not hist:
        return v[:p]          # 116 维基座，给 v1 的老网络用
    v[p:] = history_vec(infoset)
    return v


def _runs(h, need):
    """h 是 15 个计数（3..A、2、小王、大王），返回最长连续段长度。need=1 看单张段，need=2 看对子段。"""
    best = 0
    cur = 0
    for i in range(12):                 # 只看 3..A，2 和王不能连
        if h[i] >= need:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def min_plays(h):
    """贪心估「还要出几手才能走完」。只用来给网络一个形状感，不追求最优。"""
    h = list(h)
    n = 0
    while True:
        tot = sum(h)
        if tot == 0:
            return n
        # 王炸
        if h[13] and h[14]:
            h[13] = h[14] = 0
            n += 1
            continue
        # 炸弹
        if 4 in h:
            h[h.index(4)] = 0
            n += 1
            continue
        # 最长顺子
        if _runs(h, 1) >= 5:
            best = (0, -1)
            i = 0
            while i < 12:
                if h[i] >= 1:
                    j = i
                    while j < 12 and h[j] >= 1:
                        j += 1
                    if j - i >= 5 and j - i > best[0]:
                        best = (j - i, i)
                    i = j
                else:
                    i += 1
            ln, st = best
            if ln >= 5:
                for i in range(st, st + ln):
                    h[i] -= 1
                n += 1
                continue
        # 连对
        if _runs(h, 2) >= 3:
            best = (0, -1)
            i = 0
            while i < 12:
                if h[i] >= 2:
                    j = i
                    while j < 12 and h[j] >= 2:
                        j += 1
                    if j - i >= 3 and j - i > best[0]:
                        best = (j - i, i)
                    i = j
                else:
                    i += 1
            ln, st = best
            for i in range(st, st + ln):
                h[i] -= 2
            n += 1
            continue
        if 3 in h:
            h[h.index(3)] -= 3
            n += 1
            continue
        if 2 in h:
            h[h.index(2)] -= 2
            n += 1
            continue
        for i in range(NR):
            if h[i]:
                h[i] -= 1
                break
        n += 1


def hand_struct(h):
    """残余手牌的结构：单/对/三/炸的张数、最少手数、最长顺子、王的数量等。"""
    singles = sum(1 for x in h if x == 1)
    pairs = sum(1 for x in h if x == 2)
    trips = sum(1 for x in h if x == 3)
    bombs = sum(1 for x in h if x >= 4)
    return [singles / 5.0,
            pairs / 5.0,
            trips / 5.0,
            bombs / 3.0,
            min_plays(h) / 10.0,
            _runs(h, 1) / 12.0,
            _runs(h, 2) / 8.0,
            (1 if h[13] else 0) + (1 if h[14] else 0),
            1.0 if h[12] else 0.0,
            sum(h) / 20.0]


def action_vec(action):
    """32 维动作编码。"""
    v = [0.0] * ACT_DIM
    c = counts(action)
    for i in range(NR):
        v[i] = c[i] * 0.25
    t, rank = move_type(list(action))
    v[NR + t] = 1.0
    v[NR + NT] = rank / 15.0
    return v


def action_vec_ext(action, hand):
    """42 维动作编码：32 维基座 + 出完这手之后残余手牌的 10 维结构特征。

    hand 是我当前手里每个点数的张数（counts 的结果）。
    """
    c = counts(action)
    v = [0.0] * ACT_DIM_EXT
    for i in range(NR):
        v[i] = c[i] * 0.25
    t, rank = move_type(list(action))
    v[NR + t] = 1.0
    v[NR + NT] = rank / 15.0
    rem = [max(0, hand[i] - c[i]) for i in range(NR)]
    v[ACT_DIM_BASE:] = hand_struct(rem)
    return v
