// 候选生成回归：9720 个真实局面，比对 (牌型, 主牌, 张数) 桶集合。
// 斗地主游戏 JS 的位置用环境变量 PSTORE_DZDZ 覆盖，数据目录用 DD_DATA。
import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const ROOT = process.env.PSTORE_DZDZ || '/www/project/PStore/src/games/doudizhu'
const DATA = process.env.DD_DATA || path.join(HERE, '..', 'data')
const R = await import(path.resolve(ROOT, 'rules.js'))

const cases = JSON.parse(fs.readFileSync(path.join(DATA, 'legal_cases.json'), 'utf8'))

function toIds (ranks) {
  const used = {}
  return ranks.map(r => {
    const k = used[r] || 0
    used[r] = k + 1
    return R.cardOf(r, k)
  })
}

let bad = 0
const samples = []
for (let ci = 0; ci < cases.length; ci++) {
  const c = cases[ci]
  const hand = toIds(c.hand)
  const last = toIds(c.last)
  const all = R.candidates(hand, last)
  // 过牌（空动作）单独看：台面上有牌时必须给出
  const canPass = all.some(a => a.length === 0)
  const got = new Set(all.filter(a => a.length)
    .map(a => { const m = R.moveType(a); return m[0] + '_' + m[1] + '_' + a.length }))
  const want = new Set(c.keys.filter(k => k[2] > 0).map(k => k[0] + '_' + k[1] + '_' + k[2]))
  if (canPass !== (c.last.length > 0)) {
    bad++
    if (samples.length < 6) samples.push({ i: ci, pass: canPass, last: c.last })
    continue
  }
  let ok = got.size === want.size
  if (ok) for (const k of want) if (!got.has(k)) { ok = false; break }
  if (!ok) {
    bad++
    if (samples.length < 6) {
      samples.push({ i: ci, missing: [...want].filter(k => !got.has(k)), extra: [...got].filter(k => !want.has(k)) })
    }
  }
}
console.log('用例', cases.length, '不一致', bad, '一致率', (100 * (1 - bad / cases.length)).toFixed(2) + '%')
if (samples.length) console.log(JSON.stringify(samples, null, 1))
