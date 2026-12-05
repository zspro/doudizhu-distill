"""把训练好的学生导出成词典笔能加载的 ES 模块（权重用 base64 的 float32）。

支持多个 ckpt 合成一个集成：--ckpt a.pt,b.pt,c.pt。
集成不是更大的模型，而是三个同结构网络的候选打分各自 z-score 后平均——
实测比任一单网对规则基线高 3 个点，蒸馏回单网只能收回 0.4 点，赚的是分歧。
"""
import argparse
import base64
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO, CKPT                        # noqa: E402
import features as feat                             # noqa: E402
from train import load_student                      # noqa: E402


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode()


HEAD = """// 自动生成，别手改。%d 个参数 × %d 个网络，约 %.0f KB（float32，base64 存）。
// 笔上没有 atob，所以 base64 解码是手写的；每一步都只碰整数，QuickJS 上很快。
//
%s

// 解码用查表：28 万个字符逐个调用 indexOf 在 QuickJS 上要卡一两秒，
// 先把 charCode -> 6 bit 的映射拍成一张表，循环里只剩一次数组取值。
var B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
var B64_TAB = (function () {
  var t = new Uint8Array(128)
  for (var i = 0; i < B64.length; i++) t[B64.charCodeAt(i)] = i
  return t
})()

function b64f32 (s) {
  var n = s.length;
  while (n > 0 && s.charCodeAt(n - 1) === 61) n--;          // 去掉末尾的 '='
  var out = new Uint8Array((n * 3) >> 2);
  var acc = 0, bits = 0, p = 0;
  for (var i = 0; i < n; i++) {
    acc = (acc << 6) | B64_TAB[s.charCodeAt(i)];
    bits += 6;
    if (bits >= 8) { bits -= 8; out[p++] = (acc >> bits) & 255; }
  }
  return new Float32Array(out.buffer, 0, p >> 2);
}

var STUDENT_META = { stateDim: %d, actDim: %d, h: %d, h2: %d, n: %d };

var STUDENT_B64 = [
"""

TAIL = """];

// 解码完就把 base64 字符串放掉：三份加起来 1.6 MB，笔上的堆不宽裕
function studentWeights () {
  var out = []
  for (var i = 0; i < STUDENT_B64.length; i++) {
    var b = STUDENT_B64[i]
    var W = {
      stateDim: STUDENT_META.stateDim, actDim: STUDENT_META.actDim,
      h: STUDENT_META.h, h2: STUDENT_META.h2
    };
    for (var k in b) W[k] = b64f32(b[k])
    STUDENT_B64[i] = null
    out.push(W)
  }
  return out
}

export { studentWeights, STUDENT_META }
"""

NAMES = ['W1s', 'b1s', 'W1a', 'b1a', 'W2', 'b2', 'W3', 'b3']
KEYS = ['se.weight', 'se.bias', 'ae.weight', 'ae.bias', 'h.weight', 'h.bias', 'o.weight', 'o.bias']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(CKPT / 'student.pt'),
                    help='逗号分隔多个 ckpt 时导出成集成')
    ap.add_argument('--out', default=str(REPO / 'js/weights.js'))
    args = ap.parse_args()

    nets = []
    for p in args.ckpt.split(','):
        m = load_student(p.strip())
        nets.append({k: v.detach().numpy() for k, v in m.state_dict().items()})

    h, h2 = nets[0]['se.weight'].shape[0], nets[0]['h.weight'].shape[0]
    state_dim = nets[0]['se.weight'].shape[1]
    act_dim = nets[0]['ae.weight'].shape[1]
    for d in nets:
        if d['se.weight'].shape[1] != state_dim:
            raise SystemExit('几个网络的输入维度不一致（v1 116 / v2 242 不能混）')
    for d in nets:
        if d['se.weight'].shape[0] != h or d['h.weight'].shape[0] != h2:
            raise SystemExit('几个网络的宽度不一致，没法集成')
    nparam = sum(v.size for v in nets[0].values())

    parts = []
    for d in nets:
        body = []
        for name, k in zip(NAMES, KEYS):
            body.append('    %s: "%s"' % (name, b64(d[k])))
        parts.append('  {\n' + ',\n'.join(body) + '\n  }')
    if len(nets) == 1:
        note = ('// 一个网络，动作 42 维：除了牌型本身，还带上「出完这手之后剩下的牌\n'
                '// 散成几手」的 10 个结构特征。同一副 1200 局打 DouZero 41.9%，\n'
                '// 比上一版三个 32 维网络的集成（38.9%）高 3 个点，推理还只跑一遍。')
    else:
        note = ('// 几个网络各自把候选打分 z-score 后平均：分歧处互相抵消才是收益来源。\n'
                '// 蒸馏回单网只能收回其中很小一部分，所以宁可多跑几遍。')
    src = (HEAD % (nparam, len(nets), nparam * 4 * len(nets) / 1024.0,
                   note, state_dim, act_dim, h, h2, len(nets))
           + ',\n'.join(parts) + TAIL)
    open(args.out, 'w').write(src)
    print('写出 %s  网络 %d  参数 %d  体积 %.0f KB'
          % (args.out, len(nets), nparam * len(nets), nparam * 4 * len(nets) / 1024.0))


if __name__ == '__main__':
    main()
