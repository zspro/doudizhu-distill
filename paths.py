"""集中路径配置。

repo 内路径全部由本文件推导；外部上游仓库（DouZero / PerfectDou / AlphaDou /
dz_ckpt 权重 / PStore 斗地主目录）不在本仓库内，通过环境变量指向本机位置，
不设置时回落到服务器上的默认布局。
"""
import os
from pathlib import Path

REPO        = Path(__file__).resolve().parent
DATA        = Path(os.environ.get('DD_DATA', str(REPO / 'data')))
CKPT        = REPO / 'ckpt'
ARENA_DIR   = REPO / 'arena'

# 外部依赖（不随仓库分发，位置可用环境变量覆盖）
DOUZERO     = Path(os.environ.get('DOUZERO_HOME',     '/home/DouZero'))
PERFECTDOU  = Path(os.environ.get('PERFECTDOU_HOME',  '/home/PerfectDou'))
ALPHADOU    = Path(os.environ.get('ALPHADOU_HOME',    '/home/AlphaDou'))
DZ_CKPT     = Path(os.environ.get('DZ_CKPT_HOME',     '/home/dz_ckpt'))
# PStore 内置斗地主游戏目录（JS 对拍测试的对象）
PSTORE_DZDZ = Path(os.environ.get('PSTORE_DZDZ', '/www/project/PStore/src/games/doudizhu'))
