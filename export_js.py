"""把训练好的学生导出成端侧 JS 运行时能加载的 ES 模块（权重用 base64 的 float32）。"""
import argparse
import base64
import sys

import numpy as np
import torch

from paths import REPO, CKPT                        # noqa: E402
import features as feat                             # noqa: E402
from train import Student                           # noqa: E402


def b64(arr):
    return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode()


TEMPLATE = """// 自动生成，别手改。%d 个参数，约 %.0f KB（float32，base64 存）。
// 笔上没有 atob，所以 base64 解码是手写的；每一步都只碰整数，QuickJS 上很快。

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

var STUDENT_META = { stateDim: %d, actDim: %d, h: %d, h2: %d };

var STUDENT_B64 = {
%s
};

function studentWeights () {
  var W = {
    stateDim: STUDENT_META.stateDim, actDim: STUDENT_META.actDim,
    h: STUDENT_META.h, h2: STUDENT_META.h2
  };
  for (var k in STUDENT_B64) W[k] = b64f32(STUDENT_B64[k]);
  return W;
}

export { studentWeights, STUDENT_META }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(CKPT / 'student.pt'))
    ap.add_argument('--out', default=str(REPO / 'js/weights.js'))
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location='cpu')
    m = Student(ck['h'], ck['h2'])
    m.load_state_dict(ck['model'])
    m.eval()
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    body = []
    # 名字直接对到 nn.js 里用的那些（W1s 状态第一层、W1a 动作第一层……），
    # 免得中间再套一层映射——笔上每次启动都要跑一遍，少一层少一次出错机会。
    names = ['W1s', 'b1s', 'W1a', 'b1a', 'W2', 'b2', 'W3', 'b3']
    for name, k in zip(names, ['se.weight', 'se.bias', 'ae.weight', 'ae.bias',
                               'h.weight', 'h.bias', 'o.weight', 'o.bias']):
        body.append('  %s: "%s"' % (name, b64(sd[k])))
    nparam = sum(v.size for v in sd.values())
    src = TEMPLATE % (nparam, nparam * 4 / 1024.0, feat.STATE_DIM, feat.ACT_DIM,
                      ck['h'], ck['h2'], ',\n'.join(body))
    open(args.out, 'w').write(src)
    print('写出 %s  参数 %d  体积 %.0f KB' % (args.out, nparam, nparam * 4 / 1024.0))


if __name__ == '__main__':
    main()
