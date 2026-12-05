// 设备上的真实自对弈：只管「不非法、不卡、候选数」
// 斗地主游戏 JS 的位置用环境变量 PSTORE_DZDZ 覆盖。
import path from 'path'
import { fileURLToPath } from 'url'

const ROOT = process.env.PSTORE_DZDZ || '/www/project/PStore/src/games/doudizhu'
const R = await import(path.resolve(ROOT, 'rules.js'))
const { think } = await import(path.resolve(ROOT, 'ai.js'))

let seed = 12345
const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x80000000 }
const N = Number(process.argv[2] || 60)

let landWins = 0, decisions = 0, illegal = 0, maxCands = 0, maxMs = 0, sumMs = 0, longGames = 0
for (let g = 0; g < N; g++) {
  let st = R.newGame(rnd)
  let steps = 0
  while (!st.over) {
    const pos = st.turn
    const nc = R.candidates(st.hands[pos], st.last).length
    if (nc > maxCands) maxCands = nc
    const t0 = process.hrtime.bigint()
    const mv = think(st, pos)
    const dt = Number(process.hrtime.bigint() - t0) / 1e6
    sumMs += dt
    if (dt > maxMs) maxMs = dt
    decisions++
    const nx = R.act(st, pos, mv)
    if (nx === st) { illegal++; console.log('ILLEGAL', pos, JSON.stringify(mv)); break }
    st = nx
    if (++steps > 400) { longGames++; break }
  }
  if (st.winner === 'landlord') landWins++
}
console.log('对局', N, '决策', decisions, '非法', illegal, '超长', longGames)
console.log('地主胜率', (100 * landWins / N).toFixed(1) + '%',
  '平均', (sumMs / decisions).toFixed(2) + 'ms', '最慢', maxMs.toFixed(1) + 'ms', '最大候选数', maxCands)
