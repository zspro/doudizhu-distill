// 学生网络的前向。结构与 train.py 的 Student 一致：
//   状态 116 -> H（每个决策算一次）
//   动作 32  -> H（每个候选算一次）
//   拼接 2H -> H2 -> 1（每个候选算一次）
// 之所以拆成两半，是为了让 45k 次乘加里最大的一块只算一遍。

function makeScorer(W) {
  var S = W.stateDim, A = W.actDim, H = W.h, H2 = W.h2;
  var W1s = W.W1s, b1s = W.b1s, W1a = W.W1a, b1a = W.b1a;
  var W2 = W.W2, b2 = W.b2, W3 = W.W3, b3 = W.b3;
  var hs = new Float32Array(H);
  var ha = new Float32Array(H);
  var cat = new Float32Array(2 * H);
  var h2 = new Float32Array(H2);

  return function scoreActions(stateVec, actVecs) {
    var i, j, acc;
    for (j = 0; j < H; j++) {
      acc = b1s[j];
      var base = j * S;
      for (i = 0; i < S; i++) acc += W1s[base + i] * stateVec[i];
      hs[j] = acc > 0 ? acc : 0;
    }
    for (j = 0; j < H; j++) cat[j] = hs[j];

    var out = new Float32Array(actVecs.length);
    for (var n = 0; n < actVecs.length; n++) {
      var a = actVecs[n];
      for (j = 0; j < H; j++) {
        acc = b1a[j];
        var ab = j * A;
        for (i = 0; i < A; i++) acc += W1a[ab + i] * a[i];
        var v = acc > 0 ? acc : 0;
        ha[j] = v;
        cat[H + j] = v;
      }
      for (j = 0; j < H2; j++) {
        acc = b2[j];
        var bb = j * 2 * H;
        for (i = 0; i < 2 * H; i++) acc += W2[bb + i] * cat[i];
        h2[j] = acc > 0 ? acc : 0;
      }
      acc = b3[0];
      for (j = 0; j < H2; j++) acc += W3[j] * h2[j];
      out[n] = acc;
    }
    return out;
  };
}

function argmaxBest(scores) {
  var best = 0;
  for (var i = 1; i < scores.length; i++) if (scores[i] > scores[best]) best = i;
  return best;
}

module.exports = { makeScorer: makeScorer, argmaxBest: argmaxBest };
