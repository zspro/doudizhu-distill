# 导出与部署：从 ckpt 到端侧游戏

把训练好的学生模型装进 PStore 内置斗地主游戏的完整流程。每一步后面
跟着质量门，不过门的不要往下走。

## 两条导出命令

| 命令 | 输出格式 | 用途 |
|---|---|---|
| `export_js.py` | 单网，`W1a/W1s/W2/W3` 分层布局 | 通用导出/回归比对 |
| `tools/export_js_ens.py` | **PStore 集成数组格式**（`studentWeights()` 返回 `W[]`，多个 ckpt 逗号分隔即集成） | **线上部署用这个** |

两者解码均带内置自检（base64 float32，QuickJS 兼容的手写 atob）。

## 部署流程（以 stu_pd6k.pt 为例）

```bash
# 1. 导出（集成格式 = PStore nn.js 消费的格式）
python tools/export_js_ens.py --ckpt ckpt/stu_pd6k.pt --out /tmp/new_weights.js
#    历史验证过导出路径是确定性的：ab_ext_42.pt 导出的结果与当时 PStore
#    线上的 weights.js 逐字节相同。

# 2. Python 端生成对拍用例
#    2a. 必需：完整对局轨迹（parity_js.mjs 的输入；ckpt 必须传待部署的那个，
#        默认的 student.pt 只是回归基线！）
python dump_replay.py ckpt/stu_pd6k.pt data/replay.json 24
#    2b. 可选：60 局面用例（js/parity_cases.json，端上 js/parity.js 自检用，
#        harness 不消费它）
python dump_parity.py
python dump_legal.py       # 9720 个候选生成回归用例 -> data/legal_cases.json

# 3. 换权重：把新 weights.js 覆盖到 PStore 的 src/games/doudizhu/
#    （parity_js.mjs 读的就是这个目录的 weights.js，所以对拍必须在
#    换完之后跑；不想动正式目录就先开个分支或用 PSTORE_DZDZ 指到
#    一个拷贝出来的游戏目录）
cp /tmp/new_weights.js /www/project/PStore/src/games/doudizhu/weights.js

# 4. JS 端四层对拍
node harness/parity_js.mjs   # 读 data/replay.json；状态向量/候选集合/打分/选择必须 100%
node harness/legal_js.mjs    # 候选集合回归（历史基线 99.99%，见下）
node harness/selfplay_js.mjs 30   # 自对弈冒烟：无非法步、耗时正常

# 5. 全部通过后再回归游戏、走构建发布
```

## 质量门

- `parity_js.mjs` 四层（状态向量 / 候选集合 / 每候选打分 / 最终选择）
  必须全部 100% 一致——任何一层对不上都说明 Python 与 JS 实现分叉了。
- `legal_js.mjs` 历史基线 99.99%（9720 用例差 1 个）：PStore 2026-11 修过
  「三家长牌」规则，而 Python 参考用例是 10 月生成的，属已知漂移而非缺陷。
- 导出的 weights.js 若要与某个 ckpt 逐字节比对，用 `export_js_ens.py`
  重新导出后 diff 即可（浮点路径是确定性的）。

## 注意事项

- 动作编码跟着权重走：42 维模型（act-ext）在 JS 端要用
  `actionVecExt(候选, 当前手牌计数)`，32 维老模型用 `actionVec`——
  `ai.js` 与 `harness/parity_js.mjs` 都有这个分支，别混用。
- PStore 的 `weights.js` 是数组格式；单个网络也是长度 1 的数组（`n: 1`）。
- 集成推理 = 各网络打分先 z-score 再平均（`nn.js makeEnsemble`），
  分歧处互相抵消是收益来源，不要「合成一个网」。
- 换线上模型前建议：新旧模型头对头 500 副（`arena.py --a student2
  --b student`）确认显著不劣，再走设备端灰度。
