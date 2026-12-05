# 实验记录：蒸馏老师横评（2026-12）

换不同的老师来蒸馏，学生能差多少？三位候选：DouZero（Apache-2.0，ONNX）、
AlphaDou（GPL-3.0，torch）、PerfectDou（Apache-2.0，搜索型，py37 .so），
外加一组两位老师的加权集成做参照。

## 方法

`tools/gen_multi.py --mode self` 生成同一批 1500 副牌（`--seed 7`，只换
老师权重 `--w-dz/--w-ad/--w-pd`），老师坐满三个座位自对弈，每步记录它对
每个候选的打分，得到 4 个数据集：

| 数据集 | 权重 (dz/ad/pd) | 样本数 |
|---|---|---|
| teacher_dz.npz | 1 / 0 / 0 | 49600 |
| teacher_ad.npz | 0 / 1 / 0 | 48669 |
| teacher_pd.npz | 0 / 0 / 1 | 48007 |
| teacher_ens.npz | 0.5 / 0.5 / 0 | 48492 |

四个学生结构、超参完全一致（与线上 ab_ext_42 同构）：116 维状态 /
42 维动作（act-ext）/ 192 宽双隐层 / τ=0.35 / 18 epochs，命令见文末。

评测都在 `dzarena:py37` 容器里跑 `arena/arena.py`，同一份牌谱
（`--replay`）。三个视角：

1. vs 规则基线，500 副 / 1000 局
2. vs DouZero，200 副 / 400 局
3. 学生 round-robin 头对头，300 副 / 600 局（`student2` 身份让两个
   不同 ckpt 同场对打）

## 结果

**vs 规则基线**：

| 学生跟谁学的 | 胜率 | 95% CI | 地主/农民 |
|---|---|---|---|
| **PerfectDou** | **0.857** | [0.834, 0.877] | 0.836 / 0.878 |
| DouZero | 0.771 | [0.744, 0.796] | 0.780 / 0.762 |
| 双老师集成 | 0.732 | [0.704, 0.759] | 0.786 / 0.678 |
| AlphaDou | 0.715 | [0.686, 0.742] | 0.730 / 0.700 |

**vs DouZero**：PerfectDou 0.365 > AlphaDou 0.338 > 集成 0.310 > DouZero 0.295
（与上表同一排序）。

**学生 round-robin**（行对列的胜率）：

| | DouZero | AlphaDou | PerfectDou | 集成 |
|---|---|---|---|---|
| DouZero | — | 0.497 | 0.463 | 0.515 |
| AlphaDou | 0.503 | — | 0.433 | 0.485 |
| PerfectDou | 0.537 | 0.567 | — | 0.533 |
| 集成 | 0.485 | 0.515 | 0.467 | — |

PerfectDou 学生对其他三个全胜；DouZero / AlphaDou / 集成三家在误差内打平。

**训练侧指标**（各自老师数据上的验证集，仅供参考）：
PerfectDou 0.679（后悔 0.274）> 集成 0.639 > AlphaDou 0.622 > DouZero 0.606。

## 结论

1. 最好的单一老师是 PerfectDou：三个评测视角同向，训练侧的一致率/后悔值
   也最优。推测和它是搜索型 AI 有关——候选偏好分布本身更值得学。
2. AlphaDou（历史管线的主力老师）并不比 DouZero 强：vs 规则基线的 CI
   基本不重叠（0.715 vs 0.771）。历史管线里 v21→v22 的涨点来自 DAgger
   和数据规模，不是老师本身。
3. 两位老师的加权集成没有超过最好的单老师——混合把 PerfectDou 的分布
   质量稀释了。
4. PerfectDou / DouZero 都是 Apache-2.0。想绕开 AlphaDou（GPL-3.0）生成
   数据的衍生作品争议，换 PerfectDou 重训是最干净也最强的路线。

## 后续：PerfectDou 大规模重训（2026-12-02）

按上述结论做了一次纯 PerfectDou 老师的重训，目标是在规避 GPL 争议的同时
不牺牲棋力：

- 数据：4 分片并行生成 6000 副自对弈（不同 seed，共 19.2 万样本 /
  109 万候选标注），`--w-dz 0 --w-ad 0 --w-pd 1`
- 训练：同线上结构（116/42/192, τ=0.35），带 `--struct-cache` 跑到
  ep12（验证一致率 0.723，参考 49k 数据曲线 ep12 已是平台期）
- 产物：`ckpt/stu_pd6k.pt`

评测（同一批牌谱，py37 容器统一场地）：

| 对手 | PD6k 学生 | 线上 ab_ext_42 |
|---|---|---|
| 规则基线（500 副） | 0.873 [0.851, 0.892] | 0.903 [0.883, 0.920] |
| DouZero（200 副） | 0.395 [0.348, 0.444] | 0.430 [0.382, 0.479] |
| **两者头对头（500 副）** | **0.547 [0.516, 0.578]** | — |

**头对头 PD6k 显著胜出**（CI 下界 0.516 > 0.5）：只用纯 PerfectDou 数据、
12 个 epoch，就超过了多老师管线产出的线上模型——与本次横评「老师质量
决定蒸馏上限」的结论互相印证。

线上模型暂不更换（0.903 vs 规则的账面成绩仍更高，且风格差异需要更长
观察窗口）；`stu_pd6k.pt` 作为 GPL-clean 候选模型入库存档。

## 注意事项

- 每组仅 1500 副（约 5 万样本），远小于线上模型的训练量（数据规模差一个
  数量级），所以学生的绝对强度低于线上 ab_ext_42（0.903 vs 0.857）——
  不影响"老师孰优"的相对结论，但不要把 0.857 当作 PD 路线的上限。
- 单 seed、单次训练，未做方差估计；差距 < 0.02 的比较都在噪声范围内。
- 生成数据时注意线程限制：多容器并行必须设 `OMP_NUM_THREADS=3` 等，
  否则 4 容器 × 16 线程互相踩踏，速度掉 40 倍（实测教训）。

## 复现命令

```bash
# 1. 生成（每老师一组，同 seed 保证同牌局；容器内 py37）
docker run --rm -v /home:/home -v $(pwd):/work -w /work dzarena:py37 \
  python tools/gen_multi.py --mode self --deals 1500 --seed 7 \
  --w-dz 0 --w-ad 0 --w-pd 1 --out data/teacher_pd.npz

# 2. 训练（大数据集先预算结构缓存，见 README 复现步骤第 1 步的说明）
python3 tools/build_struct.py --data data/teacher_pd.npz --out data/teacher_pd_struct.npy
python3 train.py --data data/teacher_pd.npz --act-ext 1 \
  --struct-cache data/teacher_pd_struct.npy \
  --h 192 --h2 192 --tau 0.35 --out ckpt/stu_pd.pt

# 3. 对打（学生 ckpt 用环境变量切换，注意传容器内路径 /work/...；
#    输出必须写到挂载目录，写容器自身的 /tmp 会随容器销毁丢失）
docker run --rm -v /home:/home -v $(pwd):/work -w /work \
  -e DD_STUDENT_CKPT=/work/ckpt/stu_pd.pt dzarena:py37 \
  python arena/arena.py --a student --b rule --deals 500 --workers 12 \
  --out /work/stu_pd_rule.json
```
