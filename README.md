# 「幸运萝卜的妙趣游乐」助手：巫数乱斗、环带斗牌

*Arknights: Endfield — helper for the event Lucky Carrot's Games of Wonder: Witch's Darkjack and Band Uprising*

《明日方舟：终末地》1.7 版本活动「幸运萝卜的妙趣游乐」里两个卡牌玩法的助手。看屏幕、记牌、给出这一手怎么打，也能自己点。

- **环带斗牌**（Band Uprising）：规则就是斗地主（军阀 = 地主）。
- **巫数乱斗**（Witch's Darkjack）：4 人比点数，一局多轮，中间进商店买祝福和改牌库。

只截取游戏画面、用普通的鼠标点击，不读内存，不改游戏文件。用它自动打真人匹配会不会被处罚，没有验证过。

## 效果

| 玩法 | 测法 | 成绩 |
| --- | --- | --- |
| 环带斗牌 | 出牌模型 HyperDou-Net，1200 副牌，和其他公开模型混打 | 胜率 66.3%（AlphaDou 64.9%，DouZero-WP 64.1%） |
| 巫数乱斗 | 自写模拟器，对手按真人水平校准 | 夺冠率 82.7%（四人随机是 25%） |

都是模拟里的数字。真人局打得少，还说明不了真人桌上的胜率。

## 安装

Windows，Python 3.12。游戏窗口化或全屏都行，画面要 16:9，窗口要完整露出来。

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

只玩环带斗牌到这里就够了。巫数乱斗的模拟器是 C++，第一次运行时自动编译，需要 `g++`（MSYS2 的 `mingw-w64-ucrt-x86_64-gcc`，在 `PATH` 里或装在 `C:\msys64`）和支持 AVX2 的处理器。

游戏以管理员身份运行，所以要自动点击时，助手也得是管理员。启动脚本会用 `sudo` 提权（Windows 11 24H2 起自带，在「设置 → 系统 → 高级」里打开）；没有 `sudo` 就在管理员终端里运行。

## 使用

环带斗牌：

| 命令 | 作用 |
| --- | --- |
| `start-ddz.cmd` | 只提示；按 Ctrl+F9 开始或停止自动打 |
| `start-ddz.cmd --train --games 3` | 训练模式自己打 3 局 |
| `start-ddz.cmd --match --games 3` | 真人匹配自己打 3 局 |
| `start-ddz.cmd --match --bombs 1 --lords 2` | 做任务：打出 1 次炸弹、以军阀身份赢 2 局，做满就停 |

巫数乱斗：

| 命令 | 作用 |
| --- | --- |
| `start-live.cmd` | 只提示，等游戏打开，随游戏关闭 |
| `start-auto.cmd` | 提示；按 Ctrl+F9 开始或停止自动打 |
| `start-match.cmd --games 3` | 真人匹配自己打 3 局 |

## 它怎么决定

环带斗牌（细节见 [docs/DDZ.md](docs/DDZ.md)）：

1. 牌面用一个小网络认，记牌本随时和画面对账，读不清的一手只按合法牌型猜，之后对不上就改。
2. 抢不抢用 31,588 副牌拟合的公式，按另外两家抢了没有分情况算。
3. 找得到必赢的顺序就照着走，否则问 HyperDou-Net（用 numpy 推理，不需要显卡）。

巫数乱斗（规则和数据见 [docs/RULES.md](docs/RULES.md)）：

1. `wb/engine.py` 是照规则写的完整模拟器，`native/` 是同一套规则的 C++ 版，测试按同样的种子逐局对照。
2. 商店和选牌用在模拟器里练出来的策略 `actor4`。
3. 抽牌还是停牌，每次从当前局面往后模拟，用 `value9` 估计终局。

## 目录

| 路径 | 内容 |
| --- | --- |
| `wb/ddz/` | 环带斗牌：规则、记牌、认画面、出牌、点击 |
| `wb/` 其余 | 巫数乱斗：模拟器、策略、认画面、点击 |
| `native/` | C++ 模拟器和搜索 |
| `scripts/` | 助手入口，训练和评测脚本 |
| `tools/` | 开发时用的小工具 |
| `runs/` | 练好的权重和评测结果；助手的记录也写在这里，不进仓库 |
| `tests/` | 测试：`.venv\Scripts\python.exe -m pytest tests` |

重新训练或跑 `rl:` 开头的策略还要装 PyTorch。

## 许可证

代码和自己练的权重用 [MIT 许可证](LICENSE)。HyperDou 的权重是它作者的 MIT 许可证，游戏素材不在其中，见下。

## 来源

- 环带斗牌的出牌模型：[HyperDou](https://github.com/ysyms/HyperDou)，作者 ysyms，MIT 许可证，原文在 [wb/assets/HYPERDOU.md](wb/assets/HYPERDOU.md)。
- 巫数乱斗的规则和数值：[华法琳 Wiki](https://warfarin.wiki/cn/cardgame/blackjack) 和 `docs/RULES.md` 里列出的帖子、录像。
- 游戏素材归《明日方舟：终末地》的权利方所有。
