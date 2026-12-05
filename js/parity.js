// 逐位对拍：从同一批局面出发，JS 算出来的状态向量 / 动作向量 / 分数必须和 Python 一致。
var fs = require('fs');
var F = require('./features.js');
var NN = require('./nn.js');
var W = require('./weights.js');

var cases = JSON.parse(fs.readFileSync(__dirname + '/parity_cases.json', 'utf8'));
var w = W.studentWeights();
var score = NN.makeScorer(w);

var maxState = 0, maxAct = 0, maxScore = 0, agree = 0;
cases.forEach(function (c) {
  var sv = F.stateVec({
    pos: c.pos, hand: c.hand, unseen: c.unseen, lastMove: c.lastMove,
    actionSeq: c.actionSeq, left: c.left, bombs: c.bombs, played: c.played
  });
  for (var i = 0; i < sv.length; i++) maxState = Math.max(maxState, Math.abs(sv[i] - c.state[i]));

  var avs = c.cands.map(function (a) { return F.actionVec(a); });
  avs.forEach(function (av, j) {
    for (var i = 0; i < av.length; i++)
      maxAct = Math.max(maxAct, Math.abs(av[i] - c.actvecs[j][i]));
  });

  var out = score(Float32Array.from(sv), avs);
  for (var k = 0; k < out.length; k++)
    maxScore = Math.max(maxScore, Math.abs(out[k] - c.scores[k]));
  if (NN.argmaxBest(out) === NN.argmaxBest(Float32Array.from(c.scores))) agree++;
});

console.log('局面', cases.length);
console.log('状态向量最大误差', maxState);
console.log('动作向量最大误差', maxAct);
console.log('分数最大误差    ', maxScore);
console.log('argmax 一致     ', agree + '/' + cases.length);
