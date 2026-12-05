// 与 /home/distill/features.py 逐位一致的状态/动作编码。
// 只做整数与定点运算，词典笔上的 QuickJS 也跑得动。

var RANKS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30];
var NR = 15, NT = 16;
var STATE_DIM = NR * 3 + NT + 1 + 3 + 2 + 1 + 1 + 1 + 1 + NR * 3; // 116
var ACT_DIM = NR + NT + 1;                                         // 32
var NEXT = { landlord: 'landlord_down', landlord_down: 'landlord_up', landlord_up: 'landlord' };
var PREV = { landlord_down: 'landlord', landlord_up: 'landlord_down', landlord: 'landlord_up' };
var ORDER = ['landlord', 'landlord_down', 'landlord_up'];
var IDX = {};
for (var i = 0; i < RANKS.length; i++) IDX[RANKS[i]] = i;

function counts(cards) {
  var c = new Array(NR);
  for (var i = 0; i < NR; i++) c[i] = 0;
  for (var j = 0; j < cards.length; j++) {
    var k = IDX[cards[j]];
    if (k !== undefined) c[k]++;
  }
  return c;
}

// 牌型编号与 douzero.env.move_detector 对齐
function moveType(cards) {
  var n = cards.length;
  if (n === 0) return [0, 0];
  var cnt = {}, keys = [];
  for (var i = 0; i < n; i++) {
    if (cnt[cards[i]] === undefined) { cnt[cards[i]] = 1; keys.push(cards[i]); }
    else cnt[cards[i]]++;
  }
  keys.sort(function (a, b) { return a - b; });
  if (n === 1) return [1, cards[0]];
  if (n === 2) {
    if (cards[0] === cards[1]) return [2, cards[0]];
    if (cards[0] === 20 && cards[1] === 30) return [5, 0];
  }
  if (n === 3 && keys.length === 1) return [3, cards[0]];
  if (n === 4) {
    if (keys.length === 1) return [4, cards[0]];
    if (keys.length === 2) { for (var a in cnt) if (cnt[a] === 3) return [6, +a]; }
  }
  if (n === 5 && keys.length === 2) {
    for (var b in cnt) if (cnt[b] === 3) return [7, +b];
  }
  var seqOk = keys.indexOf(17) < 0 && keys.indexOf(20) < 0 && keys.indexOf(30) < 0;
  var contiguous = keys[keys.length - 1] - keys[0] === keys.length - 1;
  var allOne = true, allTwo = true;
  for (var q = 0; q < keys.length; q++) {
    if (cnt[keys[q]] !== 1) allOne = false;
    if (cnt[keys[q]] !== 2) allTwo = false;
  }
  if (seqOk && allOne && contiguous && n >= 5) return [8, keys[0]];
  if (seqOk && allTwo && keys.length >= 3 && contiguous) return [9, keys[0]];
  var triples = [];
  for (var r = 0; r < keys.length; r++) if (cnt[keys[r]] === 3) triples.push(keys[r]);
  if (triples.length >= 2 && triples[triples.length - 1] - triples[0] === triples.length - 1
      && triples.indexOf(17) < 0) {
    if (n === 3 * triples.length) return [10, triples[0]];
    if (n === 4 * triples.length) return [11, triples[0]];
    if (n === 5 * triples.length) return [12, triples[0]];
  }
  var quads = [];
  for (var t = 0; t < keys.length; t++) if (cnt[keys[t]] === 4) quads.push(keys[t]);
  if (n === 6 && quads.length === 1) return [13, quads[0]];
  if (n === 8 && quads.length === 1) return [14, quads[0]];
  return [15, 0];
}

function sumOf(cards) {
  var s = 0;
  for (var i = 0; i < cards.length; i++) s += cards[i];
  return s;
}

// (牌型, 主牌点数, 张数) 分桶，桶内留牌面总和最小的那一手
function canonical(legal) {
  var best = {};
  for (var i = 0; i < legal.length; i++) {
    var a = legal[i];
    var mt = moveType(a);
    var key = mt[0] + '_' + mt[1] + '_' + a.length;
    var s = sumOf(a);
    var cur = best[key];
    if (cur === undefined || s < cur.s) best[key] = { s: s, a: a };
  }
  var out = [];
  for (var k in best) out.push(best[k].a);
  return out;
}

// 上一手实际是谁打的：0 自由出牌 / 1 下家 / 2 上家
function lastRel(state) {
  var seq = state.actionSeq;
  var who = null;
  for (var i = seq.length - 1; i >= 0; i--) {
    if (seq[i].length > 0) { who = ORDER[i % 3]; break; }
  }
  if (who === null) return 0;
  if (who === NEXT[state.pos]) return 1;
  if (who === PREV[state.pos]) return 2;
  return 0;
}

function stateVec(state) {
  var v = new Float32Array(STATE_DIM);
  var p = 0, i;
  var hand = counts(state.hand);
  for (i = 0; i < NR; i++) v[p + i] = hand[i] * 0.25;
  p += NR;
  var unseen = counts(state.unseen);
  for (i = 0; i < NR; i++) v[p + i] = unseen[i] * 0.25;
  p += NR;
  var last = counts(state.lastMove);
  for (i = 0; i < NR; i++) v[p + i] = last[i] * 0.25;
  p += NR;
  var mt = moveType(state.lastMove);
  v[p + mt[0]] = 1.0;
  p += NT;
  v[p] = mt[1] / 15.0;
  p += 1;
  var rel = lastRel(state);
  v[p] = rel === 0 ? 1.0 : 0.0;
  v[p + 1] = rel === 1 ? 1.0 : 0.0;
  v[p + 2] = rel === 2 ? 1.0 : 0.0;
  p += 3;
  v[p] = state.left[NEXT[state.pos]] / 20.0;
  v[p + 1] = state.left[PREV[state.pos]] / 20.0;
  p += 2;
  v[p] = state.pos === 'landlord' ? 1.0 : 0.0;
  p += 1;
  v[p] = state.left['landlord'] / 20.0;
  p += 1;
  v[p] = Math.min(state.bombs, 6) / 6.0;
  p += 1;
  v[p] = state.lastMove.length > 0 ? 1.0 : 0.0;
  p += 1;
  var who = [state.pos, NEXT[state.pos], PREV[state.pos]];
  for (var w = 0; w < 3; w++) {
    var pl = counts(state.played[who[w]]);
    for (i = 0; i < NR; i++) v[p + i] = pl[i] * 0.25;
    p += NR;
  }
  return v;
}

function actionVec(cards) {
  var v = new Float32Array(ACT_DIM);
  var c = counts(cards);
  for (var i = 0; i < NR; i++) v[i] = c[i] * 0.25;
  var mt = moveType(cards);
  v[NR + mt[0]] = 1.0;
  v[NR + NT] = mt[1] / 15.0;
  return v;
}

module.exports = {
  RANKS: RANKS, NR: NR, NT: NT, STATE_DIM: STATE_DIM, ACT_DIM: ACT_DIM,
  counts: counts, moveType: moveType, canonical: canonical,
  stateVec: stateVec, actionVec: actionVec, next: NEXT, prev: PREV
};
