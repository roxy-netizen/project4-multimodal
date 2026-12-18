# Project 4：基于 NumPy 的 OpenCLIP 图文编码与检索

本项目在给定的 **OpenCLIP ViT-B/32** 微调权重与预处理代码之上，仅使用 NumPy 实现了图像/文本双塔前向编码、图文余弦相似度与对称对比损失，用于图文互相检索。

> 实验报告：[P4实验报告.pdf](P4实验报告.pdf) / [P4实验报告.docx](P4实验报告.docx)
> 架构图：[architecture.png](architecture.png)（红色为本人实现部分）
> GitHub 仓库：<https://github.com/roxy-netzen/project4-multimodal>

---

## 1. 本人实现范围

仅修改了以下三个文件中标记的 TODO 步骤，其余预处理、权重加载、测试入口均保持原样：

| 文件 | 内容 | 完成情况 |
|---|---|---|
| `image_encoder.py` | TODO-01～06：patchify、split_heads、MultiHeadAttention、TransformerBlock、embed、ImageEncoder | 全部完成 |
| `text_encoder.py` | TODO-07：文本因果编码、EOT 池化、投影 | 全部完成 |
| `clip.py` | TODO-08 相似度、TODO-09 对称对比损失 | 全部完成 |

共 9 组、45 处步骤空位。代码保留了题目原有的英文 Step 注释（每一处空位均有 Step 说明），并在部分关键实现处补充了中文注释。

**核心维度速查**

- 图像：`[B,3,224,224] → patchify [B,49,3072] → 投影/CLS/位置 [B,50,768] → 12 层 → 取 CLS [B,768] → 投影 [B,512] → L2 归一化`
- 文本：`[B,77] → embedding [B,77,512] → 12 层因果 Transformer → post_norm → 首个 EOT 池化 [B,512] → 投影 → L2 归一化`
- 注意力：`[B,L,D] → QKV [B,L,3D] → 分头 [B,H,L,64] → scores [B,H,L,L] → softmax → 输出 [B,L,D]`
- 相似度：`[N,512] @ [512,M] → [N,M]`
- 损失：`[B,B] → 温度缩放 → 两个方向 softmax 交叉熵 → 标量`

---

## 2. 环境要求

- 操作系统：Windows（Linux / macOS 同理）
- Python ≥ 3.9
- 依赖：`numpy >= 1.24`、`Pillow >= 10`（见 `requirements.txt`）
- 仅需 CPU，全程离线，无需 GPU 与网络

安装依赖：

```powershell
py -3 -m pip install -r requirements.txt
```

> **注意**：如果在 PowerShell 中输入 `python` 没有任何输出，说明 `python` 指向 Windows 的 Microsoft Store 占位程序（`%LOCALAPPDATA%\Microsoft\WindowsApps\python.exe`）。本说明统一使用 `py -3` 启动；也可以使用真实 Python 解释器的完整路径，或改用 PyCharm / VS Code 的集成终端。

### 从 GitHub 克隆后的准备

本仓库**不包含**体积过大的课程权重文件 `openclip.npz`（约 584.6 MB，超过 GitHub 单文件 100 MB 限制），也不包含根目录 20,000 条原始记录 `data.csv`（约 22.8 MB；本地演示只需要 `demo_data/data.csv`，已随仓库提供）。

克隆仓库后，请把课程发放的 `openclip.npz` 放到项目根目录（与 `image_encoder.py` 同级），再执行下面的复现步骤即可。`demo_data/`（10 张图片、`cases.json`、`reference.npz` 等）已随仓库提供。

---

## 3. 复现步骤

在项目根目录（`image_encoder.py`、`text_encoder.py`、`clip.py`、`openclip.npz` 所在目录）执行：

```powershell
# 1) 核心数值检查：embedding 与教师 FP32 参考比对 + 10 个演示检索案例
py -3 -B test.py --check
```

该命令会：

1. 用本人的编码器重新计算 10 张演示图片与 10 条文本的 embedding；
2. 与 `demo_data/reference.npz` 中的独立教师 FP32 参考逐元素比对（`assert_allclose`）；
3. 计算对称 CLIP loss，检查其有限且非负；
4. 自动核对 `demo_data/cases.json` 中的 10 个检索案例（5 个文搜图 + 5 个图搜文）。

`--check` 加载和编码期间**不会打印加载提示**（纯 Python 的 GELU 循环需要一些时间），请耐心等待。预期输出：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2922595728106223e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

> 10 条为演示集精选案例，只说明本实现与参考及预期结果一致，不代表完整数据集上的准确率。

如果演示数据缺失或损坏，可先执行离线核对/恢复：

```powershell
py -3 -B demo_data/rebuild.py
```

若本地有原数据集目录，可按原始 `raw/images/...` 路径恢复图片：

```powershell
py -3 -B demo_data/rebuild.py --source-root ./restored_datasets
```

只有显式加 `--download` 才会访问原图片 URL（结果仍需通过 SHA-256 校验），一般无需使用。

---

## 4. 功能试用

```powershell
# 文搜图：输入文字，输出最佳图片路径
py -3 -B test.py --text "a person riding a bicycle"

# 图搜文：输入图片路径，输出最佳 caption / headline
py -3 -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"

# 交互模式：输入文字或图片路径，输入 q 退出
py -3 -B test.py --interactive

# 导出检索结果到 results/
py -3 -B test.py --text "a basketball player" --output results
```

---

## 5. 目录结构（保持原样）

```text
project4-multimodal-student/
├── image_encoder.py          # TODO-01～06：本人实现
├── text_encoder.py           # TODO-07：本人实现
├── clip.py                   # TODO-08 / 09：本人实现
├── preprocess_image.py       # 给定，未修改
├── preprocess_text.py        # 给定，未修改
├── test.py                   # 给定，未修改
├── helpers.py                # 给定，未修改
├── openclip.npz              # 课程给定权重（约 584.6 MB，未上传，需本地放置）
├── requirements.txt
├── data.csv                  # 原始 20,000 条记录（约 22.8 MB，未上传；本地可选）
├── .gitignore                # 忽略 openclip.npz / data.csv / 缓存等
├── demo_data/                # 演示数据与参考，不可拆走或修改
│   ├── images/               # 10 张演示图片
│   ├── cases.json
│   ├── reference.npz
│   ├── data.csv
│   ├── rebuild.py
│   └── restore_sources/
├── README.md                 # 本复现说明
├── P4实验报告.pdf/.docx      # 实验报告
└── architecture.png          # 报告架构图
```

---

## 6. 实现要点（便于复查代码）

- **patchify**：`reshape(B,3,7,32,7,32) → transpose(0,2,4,1,3,5) → reshape(B,49,3072)`，patch 按行优先顺序排列。
- **split_heads**：`reshape(B,L,H,D//H) → transpose(0,2,1,3)`，得到 `[B,H,L,64]`。
- **注意力**：QKV 投影 `x @ qkv_weight.T + qkv_bias`；`np.split(x,3,axis=-1)` 拆成 Q/K/V；`scores = q @ k / sqrt(head_dim)`（K 已转置）；稳定 softmax；`out = probs @ v`；拼接回 `[B,L,D]` 后做输出投影。
- **TransformerBlock**：pre-norm 两次残差：`x = x + Attn(norm1(x))`，`x = x + MLP(norm2(x))`。
- **ImageEncoder**：`pre_norm → 12 层（causal=False）→ 取 CLS → post_norm → @ visual.proj → L2 归一化`（`visual.proj` 为 `[in,out]`，不转置）。
- **TextEncoder**：12 层必须 `causal=True`；`post_norm` 后找每行首个 `EOT=49407` 的位置并池化，再 `@ text_projection` 与 L2 归一化（`causal=False` 会让 EOT 读到后续 PAD，导致不同短文本的表示趋同）。
- **相似度**：两路输出均已 L2 归一化，内积即余弦相似度：`images @ texts.T`。
- **对比损失**：`logits = scores * exp(logit_scale)`；对 `logits` 与 `logits.T` 分别做按行 `log-sum-exp` 交叉熵（`log Σ_j exp(shifted[i,j]) - shifted[i,i]`），两个方向取平均。

---

## 7. 报告与提交说明

- 报告正文共 **3 页**（另加 1 页封面，共 4 页），满足“不超过 5 页（不含封面）”的要求。
- 报告与架构图中**红色标注**均为本人在 TODO-01～09 中实现的部分；黑色/灰色为题目给定内容。
- 提交前请替换以下占位内容：
  - 报告封面中的姓名、学号、班级。
- 报告封面、第 7 节及本 README 已填入 GitHub 链接：<https://github.com/roxy-netzen/project4-multimodal>。
- 仓库上传说明：上传代码、`demo_data/`、`architecture.png`、报告及本 `README.md`；**不要上传 `openclip.npz`**（已写入 `.gitignore`，GitHub 单文件限制 100 MB）。如仓库需保留课程原始 README，可将本文件内容合并进原 README。
