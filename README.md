# dictpen-doudizhu：端侧斗地主 AI

> **声明**：本仓库所有代码和结论都由 deepseek-flash 和 glm-5.3-flash 完成，
> 部分结论和代码未经人工审计，可能存在大量问题。


把强老师模型（AlphaDou / PerfectDou / DouZero）的选牌策略，蒸馏成一个
端侧运行的小打分网络（10.5 万参数，QuickJS 纯 CPU 前向，单步 ~2ms），
导出成 JS 模块，内置在终端应用的斗地主游戏里。
不需要 GPU/NPU 加速，也不联网调用云端模型。

## 管线总览

```
AlphaDou(GPLv3) ──┐
PerfectDou(Apache-2.0) ──┤→ 自我对弈/DAgger/多老师标注 → train.py 蒸馏 → 导出 JS → js/weights.js
DouZero(Apache-2.0) ──┘        (gen_data / gen_dagger / tools)   (export_js / export_js_ens；
                                                                   对拍: harness/)
                                                                            ↓
                                                          PStore 内置游戏 src/games/doudizhu/
```

- **学生结构**：状态 116 维 + 动作 42 维 → 共享隐层 → 每候选打分（`features.py` 定义
  编码，整数/定点运算，Python 与 JS 两边逐位一致；早期 32 维动作模型
  `student.pt` 已淘汰，仅作回归基线保留）
- **蒸馏目标**：拟合老师在候选上的整条偏好分布（z-score + 温度 τ 的 softmax，
  KL 损失），argmax 不作为拟合目标
- **DAgger**（`gen_dagger.py`）：学生自己走、老师打标，治行为克隆的复合误差

## 目录结构

```
├── train.py          # 蒸馏训练（行为克隆 + DAgger 数据 + 结构特征）
├── features.py       # 状态/动作编码（JS 端逐位对齐）
├── gen_data.py       # 老师自我对弈生成数据
├── gen_dagger.py     # DAgger：学生走、老师标
├── eval_ckpt.py      # 验证集一致率评估
├── export_js.py      # 导出 ES 模块（base64 float32 权重）
├── check_canon.py    # 候选/规范化回归
├── dump_legal.py / dump_parity.py / dump_replay.py  # 生成 JS 对拍用例
├── arena/            # 自研对战引擎（老师 vs 学生 vs 规则基线，tournament/rating）
├── tools/            # 多老师标注、PerfectDou 打分器、集成重标注、struct 缓存、集成导出
├── harness/          # JS 对拍（状态向量/候选/打分/选择四层 + 自对弈冒烟）
├── js/               # 导出产物：features/nn/weights/parity
├── ckpt/             # 模型检查点按训练数据来源分两级（详见 NOTICE）：
│                     #   stu_pd6k.pt —— Apache-2.0（纯 PerfectDou 数据）
│                     #   ab_ext_42.pt（线上模型）/ ab116 / ab242 / v21 / v22 系列 /
│                     #   student.pt —— GPL-3.0（训练数据含 AlphaDou 生成部分）
├── scripts/          # DouZero 对战脚本（match.py / match_alpha.py / rule_agent.py）
└── data/             # 训练数据不入库，按下方管线再生
```

## 复现步骤

```bash
pip install -r requirements.txt

# 0. 外部依赖（不随仓库分发，位置用环境变量覆盖，默认见 paths.py）
#    DOUZERO_HOME=/home/DouZero        github.com/kwai/DouZero          (Apache-2.0)
#    PERFECTDOU_HOME=/home/PerfectDou  Netease PerfectDou               (Apache-2.0, 含闭源 .so)
#    ALPHADOU_HOME=/home/AlphaDou      github.com/rubbyzhang/AlphaDou   (GPL-3.0)
#    DZ_CKPT_HOME=/home/dz_ckpt        DouZero 权重（.onnx）
#    PSTORE_DZDZ=PStore 的 src/games/doudizhu（JS 对拍对象）

# 1. 蒸馏训练（原始 BC 数据在 data/parts/）
#    大数据集务必先用 tools/build_struct.py 预算动作结构特征缓存（--struct-cache），
#    否则每个 epoch 都会重跑一遍纯 Python 的 hand_struct 循环，训练慢一个数量级
python tools/build_struct.py --data "data/teacher.npz" --out data/teacher_struct.npy
python train.py --data data/teacher.npz --act-ext 1 \
  --struct-cache data/teacher_struct.npy \
  --out ckpt/student.pt

# 2. DAgger 迭代
#    注意：gen_dagger.py 的打标老师是 AlphaDou（GPL-3.0 数据源，历史基线）；
#    Apache-clean 路线用 gen_multi 的 dagger 模式指定 PerfectDou 打标
python gen_dagger.py --deals 6000 --out data/dagger.npz
python tools/gen_multi.py --mode dagger --ckpt ckpt/student.pt \
  --w-dz 0 --w-ad 0 --w-pd 1 --deals 6000 --out data/dagger_pd.npz
python train.py --init ckpt/student.pt --act-ext 1 --state-ext 1 ...

# 3. 评估 / 对战
python eval_ckpt.py --ckpt ckpt/student.pt
python arena/tournament.sh            # 学生 vs 老师们 vs 规则基线
python arena/rating.py                # Bradley-Terry 强度拟合

# 4. 导出 JS + 对拍（必须零不一致）
#    完整部署顺序见 docs/export-deploy.md；对拍验证的是
#    「游戏目录当前 weights.js ↔ replay 的 ckpt」，所以先换权重再对拍
python tools/export_js_ens.py --ckpt ckpt/stu_pd6k.pt --out js/weights.js
#    对拍用例必须由「待部署的那个 ckpt」生成（默认是旧的 student.pt，注意传参）：
python dump_replay.py ckpt/stu_pd6k.pt data/replay.json 24
node harness/parity_js.mjs          # 读 data/replay.json，四层必须 100%
python dump_legal.py && node harness/legal_js.mjs
node harness/selfplay_js.mjs 60
```

## 数据再生成

训练数据不随仓库分发。各数据集按管线再生：
`gen_data.py`（自我对弈）→ `gen_dagger.py`（DAgger 轮次）→ `tools/gen_multi*.py`
（多老师集成标注）→ `tools/relabel_ens.py`（集成软标签）。
1.7G 的 `struct*.npy` / `handstruct.npy` 是 `tools/build_struct.py` 的预算缓存，
删掉后训练时会现算或用该脚本重生成。

各代 ckpt 已随本仓库分级分发（见 NOTICE）；训练数据与完整备份仍在
私有主库。

## 外部依赖与致谢

| 项目 | 用途 | 协议 |
|---|---|---|
| [AlphaDou](https://github.com/rubbyzhang/AlphaDou) | 第一位老师（RL） | GPL-3.0 |
| [PerfectDou](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou) | 第二位老师（搜索型） | Apache-2.0（`libCalculateLeftHands.so` 闭源） |
| [DouZero](https://github.com/kwai/DouZero) | 第三位老师 + 环境 | Apache-2.0 |

`card_type.json` 来自 PerfectDou 仓库。

PerfectDou 相关工具（`tools/pd_scorer.py`、`tools/probe_pd*.py`）依赖 py37
编译的 `encode` .so，只能在 py37 容器里跑。

## 实验记录

- [蒸馏老师横评](docs/teacher-comparison.md)：同一批牌局分别用
  DouZero / AlphaDou / PerfectDou / 集成标注并训练同构学生，PerfectDou
  老师的学生在全部评测视角下最强；后续用纯 PerfectDou 数据重训出
  stu_pd6k.pt，头对头显著胜过线上模型。
- [学生模型版本横评](docs/student-model-comparison.md)：ckpt/ 各代模型
  统一场地实测，0.632 → 0.903 的演进脉络与结论（动作结构特征是最大
  单项收益、出牌历史特征是噪声）。
- [导出与部署](docs/export-deploy.md)：从 ckpt 到端侧游戏的完整流程与
  质量门（两条导出命令、四层对拍、已知漂移说明、灰度建议）。

## 许可

- 代码：[Apache-2.0](LICENSE)，第三方致谢见 [NOTICE](NOTICE)
- 模型权重分两级（详见 NOTICE）：
  - `stu_pd6k.pt`（纯 PerfectDou 数据）——Apache-2.0，开源发布主线
  - `student.pt` / `ab116.pt` / `ab242.pt` / `ab_ext_42.pt` / `v21_192.pt` /
    `v22b-e_192.pt`——训练数据含 AlphaDou（GPL-3.0）生成部分，按谨慎
    原则标为 GPL-3.0 随库分发

---

[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache_2.0-blue)](LICENSE)
[![Model: stu_pd6k Apache-2.0](https://img.shields.io/badge/Model_stu__pd6k-Apache__2.0-green)](NOTICE)
[![Models: historical GPL-3.0](https://img.shields.io/badge/Historical_models-GPL__3.0-red)](NOTICE)
[![Generated by LLMs](https://img.shields.io/badge/Code_by-LLMs_(unaudited)-informational)](#声明)
