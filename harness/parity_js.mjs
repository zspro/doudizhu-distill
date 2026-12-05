// 四层对拍：状态向量 / 候选集合 / 每个候选的打分 / 最终选择。
// 任何一层对不上都能立刻定位问题，比只比「出哪张」有用得多。
// 斗地主游戏 JS 的位置用环境变量 PSTORE_DZDZ 覆盖，数据目录用 DD_DATA。
import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = process.env.PSTORE_DZDZ || '/www/project/PStore/src/games/doudizhu'
const DATA = process.env.DD_DATA || path.join(HERE, '..', 'data')
const R = await import(path.resolve(ROOT, 'rules.js'))
const F = await import(path.resolve(ROOT, 'features.js'))
const { makeScorer, makeEnsemble, argmaxBest } = await import(path.resolve(ROOT, 'nn.js'))
const wsMod = await import(path.resolve(ROOT, 'weights.js'))
// weights.js 可能返回单个权重对象，也可能是集成数组（studentWeights() -> W[]），两种都支持
const ws = wsMod.studentWeights ? wsMod.studentWeights() : wsMod.weights
const scorer = Array.isArray(ws) ? makeEnsemble(ws) : makeScorer(ws)
// 动作编码跟着权重走：42 维模型要拼「出完后残余手牌」结构特征（同 ai.js 的分支）
const META = wsMod.STUDENT_META || (Array.isArray(ws) ? ws[0] : ws)
const EXT = (META.actDim || 32) > 40

const games = JSON.parse(fs.readFileSync(path.join(DATA, 'replay.json'), 'utf8'))
const score = scorer

const ranks = cs => cs.map(c => c >> 2)
const key = cs => rankKey(cs)
function rankKey (cs) {
  const r = ranks(cs).slice().sort((a, b) => a - b)
  return r.join(',')
}
// 把「点数列表」落到手上真实存在的牌 id
function toIds (hand, wanted) {
  const pool = hand.slice()
  const out = []
  for (const r of wanted) {
    const i = pool.findIndex(c => (c >> 2) === r)
    if (i < 0) return null
    out.push(pool[i])
    pool.splice(i, 1)
  }
  return out
}

let nStep = 0, badTurn = 0, badSv = 0, badSvMax = 0, badCands = 0, badScore = 0, badPick = 0
const samples = []

for (let gi = 0; gi < games.length; gi++) {
  const g = games[gi]
  // Python 的 landlord 手牌已经含底牌（20 张），不要再让 gameFrom 加一次
  const st0 = R.gameFrom({
    landlord: g.hands.landlord,
    landlord_down: g.hands.landlord_down,
    landlord_up: g.hands.landlord_up
  }, [])
  let st = st0
  for (const s of g.steps) {
    nStep++
    if (st.turn !== s.pos) {
      badTurn++
      if (samples.length < 8) samples.push({ game: gi, step: nStep, why: 'turn', js: st.turn, py: s.pos })
      break
    }
    const hand = st.hands[s.pos]
    const cands = R.candidates(hand, st.last)
    const ai = R.aiState(st, s.pos)
    const sv = F.stateVec({
      pos: s.pos,
      hand: ranks(ai.hand),
      unseen: ranks(ai.unseen),
      lastMove: ranks(ai.lastMove),
      left: ai.left,
      bombs: ai.bombs,
      played: {
        landlord: ranks(st.played.landlord),
        landlord_down: ranks(st.played.landlord_down),
        landlord_up: ranks(st.played.landlord_up)
      },
      actionSeq: st.seq.map(ranks),
      log: st.log
    })

    // 1) 状态向量
    let mx = 0, at = -1
    for (let i = 0; i < sv.length; i++) {
      const d = Math.abs(sv[i] - s.sv[i])
      if (d > mx) { mx = d; at = i }
    }
    if (mx > 1e-6) {
      badSv++
      if (mx > badSvMax) badSvMax = mx
      if (samples.length < 8) samples.push({ game: gi, step: nStep, why: 'sv', at, js: sv[at], py: s.sv[at], mx })
    }

    // 2) 候选集合
    const jsKeys = cands.map(key).sort()
    const pyKeys = s.cands.map(key).sort()
    const sameCands = jsKeys.length === pyKeys.length && jsKeys.every((k, i) => k === pyKeys[i])
    if (!sameCands) {
      badCands++
      if (samples.length < 8) {
        samples.push({
          game: gi, step: nStep, why: 'cands',
          missing: pyKeys.filter(k => !jsKeys.includes(k)).slice(0, 4),
          extra: jsKeys.filter(k => !pyKeys.includes(k)).slice(0, 4)
        })
      }
    }

    // 3) 打分（按点数多重集对齐，顺序无关）
    let order = null
    if (sameCands) {
      const pyMap = new Map()
      s.cands.forEach((c, i) => pyMap.set(key(c), s.scores[i]))
      const hc = EXT ? F.counts(ranks(st.hands[s.pos])) : null
      const av = cands.map(c => EXT ? F.actionVecExt(ranks(c), hc) : F.actionVec(ranks(c)))
      const sc = score(sv, av)
      let smx = 0
      order = cands.map((c, i) => {
        const d = Math.abs(sc[i] - pyMap.get(key(c)))
        if (d > smx) smx = d
        return sc[i]
      })
      if (smx > 2e-3) {
        badScore++
        if (samples.length < 8) samples.push({ game: gi, step: nStep, why: 'score', mx: smx })
      }
      // 4) 最终选择
      const pick = argmaxBest(order)
      if (key(cands[pick]) !== key(s.cards)) {
        badPick++
        if (samples.length < 8) {
          samples.push({ game: gi, step: nStep, why: 'pick', js: key(cands[pick]), py: key(s.cards) })
        }
      }
    }

    // 用 Python 的实际选择推进，保证两边状态同步
    const played = toIds(hand, ranks(s.cards))
    if (played === null) {
      badTurn++
      if (samples.length < 8) samples.push({ game: gi, step: nStep, why: 'apply', cards: s.cards })
      break
    }
    st = R.act(st, s.pos, played)
    if (st.version === (st0.version || 0) && false) break
  }
}

const pct = (a, b) => b ? (100 * (1 - a / b)).toFixed(2) + '%' : '-'
console.log('步数', nStep)
console.log('回合不同步', badTurn)
console.log('状态向量不一致', badSv, '最大偏差', badSvMax.toExponential(2), '一致率', pct(badSv, nStep))
console.log('候选集合不一致', badCands, '一致率', pct(badCands, nStep))
console.log('打分超差(>2e-3)', badScore, '一致率', pct(badScore, nStep))
console.log('选择不一致', badPick, '命中率', pct(badPick, nStep))
console.log('样例', JSON.stringify(samples, null, 1))
