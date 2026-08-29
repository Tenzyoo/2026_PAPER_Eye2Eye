# Eye2Eye：Seeing Eye to Eye

简体中文 | **[English](README.md)**

本仓库包含 **Eye2Eye** 原型的开源实现：一个共享用户第一人称视角的 AR 穿戴式 AI 助手，通过联合注意、可修订的共享记忆和情境化多模态反馈进行主动协作。

<p align="center">
  <a href="https://youtu.be/ikJWvHAC5lY">
    <img src="https://img.youtube.com/vi/ikJWvHAC5lY/maxresdefault.jpg" alt="Eye2Eye 演示视频" width="80%">
  </a>
</p>
<p align="center"><i>▶ 演示视频</i></p>

## 论文介绍

> **Seeing Eye to Eye: Enabling Cognitive Alignment Through Shared First-Person Perspective in Human–AI Collaboration**
> CHI 2026 · [论文（DOI: 10.1145/3772318.3791059）](https://doi.org/10.1145/3772318.3791059)

<p align="center">
  <img src="assets/fig1_teaser.png" alt="Eye2Eye 协作闭环示例" width="90%">
</p>

### 研究动机

尽管多模态 AI 不断进步，现有的视觉助手在协作任务中仍然低效。论文识别出两个关键鸿沟：

- **沟通鸿沟（communication gulf）**——由于通道不匹配，用户必须把丰富、并行的意图翻译成串行的语音指令；
- **理解鸿沟（understanding gulf）**——AI 难以解读细微的具身线索（你在看哪里、在碰什么）。

Eye2Eye 将**第一人称视角作为人机认知对齐的通道**，用三个相互耦合的组件同时弥合两个鸿沟：

1. **联合注意协调（joint attention coordination）**——AI 从视线注视与手-物交互中推断用户当前关注点并与自己对齐，同时通过多模态反馈让自己的关注状态对用户透明；
2. **可修订记忆 / 共同常识（revisable memory / common ground）**——每次交互都会更新"物体卡片"（标签、描述、向量嵌入、交互历史），共享理解随时间积累并自我修正；
3. **反思性情境反馈（reflective situated feedback）**——反馈根据情境类型（物体识别 / 错误检查 / 知识回忆 / 行动规划）定制，以"足够引起注意且不过度打扰"的模态组合交付，用户反应再回馈到记忆中。

<p align="center">
  <img src="assets/fig2_framework.png" alt="Eye2Eye 框架总览" width="95%">
</p>
<p align="center"><i>框架总览：人与 AI 之间的双向认知闭环，由联合注意、共同常识与情境反馈三个组件介导（论文图 2）。</i></p>

### 关键机制

**注意触发（论文 §4.1）。** 只有检测到交互事件时才触发高层推理：(1) 手部关键点与物体检测框的重叠达到至少 85%；或 (2) 注视点停留在同一物体上 ≥ 6 秒。

$$
\text{(manipulation)}\ \ \mathrm{overlap}(B_{\text{hand}}, B_o) \ge 0.85,
\qquad
\text{(fixation)}\ \ \exists\, o:\ g \in B_o \ \text{sustained for}\ T_{\text{fix}} \ge 6\,\text{s}
$$

**物体卡片记忆的检索与更新（论文 §4.2 式 (1)）。** 当 $t$ 时刻发生新交互时，系统识别当前物体 $o_t$ 并编码为向量嵌入，与已存储的卡片集合 $O$ 做余弦相似度检索（仅考虑高于阈值 $\lambda$ 的候选），再经 VLM $M$ 得到检索上下文 $c_{mem}$：

$$
c_{mem} = M\Big( \arg\max_{o_i \in O,\ \mathrm{similarity}(o_t,\, o_i)\, >\, \lambda} \mathrm{similarity}(o_t,\, o_i) \Big)
$$

检索上下文与情境状态 $c_{state}$ 融合成情境化解读 $s_t$，随后更新对应的卡片条目：

$$
s_t = M\big(i_t \mid c_{mem} + c_{state},\ P_s\big),
\qquad
o_t' = M\big(s_t \mid o_t\big)
$$

交互历史不是静态日志：用户对 AI 回应的反应会以结构化条目（success / failure / pending）记录在卡片上，卡片随时间演化，实现认知的持续修正。

<p align="center">
  <img src="assets/fig5_memory.png" alt="记忆单元结构" width="70%">
</p>
<p align="center"><i>动态自修正的记忆单元（"物体卡片"）结构（论文图 5）。</i></p>

### 实验

**用户实验。** 60 名被试、2,338 条回合级交互记录，采用线性/广义线性混合效应模型（LME/GLMM）分析。相比基线，Eye2Eye：

- **错误率下降约 58%**（β = −0.93, 95% CI [−1.31, −0.55], *p* < .001）；
- 程序性任务中**交互回合数减少 23%**（β = −0.26, *p* = .002），累计错误率随时间持续下降（分类任务 −8.6%、程序性任务 −4.1%）；
- **协作体验显著更优**——流畅性（*p* = .022）、共在场感（*p* = .004）、绩效信任（*p* < .001）评分均显著更高。

<p align="center">
  <img src="assets/fig8_performance.png" alt="协作绩效对比" width="95%">
</p>
<p align="center"><i>Eye2Eye 与基线系统的协作绩效对比（论文图 8）。</i></p>

<p align="center">
  <img src="assets/fig9_subjective.png" alt="主观评分" width="95%">
</p>
<p align="center"><i>NASA-TLX 负荷与协作体验评分（论文图 9）。</i></p>

**消融实验。** 在用户实验的真实交互片段上离线评估三个消融管线：

- **消融条件**：*w/o-JA*（去联合注意）、*w/o-CG-SF*（去共同常识与情境反馈）、*w/o-JA-CG-SF*（纯基线）
- **分析方法**：对 180 个片段共产生 2,880 条评分，采用 LME 分析
- **结论**：完整管线的准确性（EMM = 5.58）与有用性（EMM = 5.25）均显著优于所有消融变体（*p* < .001）

<p align="center">
  <img src="assets/fig11_ablation.png" alt="消融评分" width="95%">
</p>
<p align="center"><i>不同管线条件下的准确性与有用性评分（论文图 11）。</i></p>

---

## 代码仓库说明

原型运行在 Apple Vision Pro + GPU 工作站上，由三个协作进程组成：

<p align="center">
  <img src="assets/fig4_pipeline.png" alt="技术管线" width="75%">
</p>
<p align="center"><i>原型的技术管线（论文图 4）。</i></p>

```
Apple Vision Pro 客户端 app（不在本仓库内）
   │  WebSocket :8080 — b"IMG"+JPEG（带红色注视点）/ b"AUD"+PCM
   ▼
realtime-dialog/LiveAPI.py                （进程 ①）
   │  Gemini Live 实时语音对话
   │  REST :29003  /getCurrentFrame  /getDialogueContext  /readWords
   ▼
pipeline/src/trigger.py   （进程 ③）
   │  注意/手部触发（注视≥6s 或 手-物重叠≥85%）
   │  CLIP 共享记忆检索 → GPT-4o 反馈计划
   │  REST :5001  /feedback  /bbox  /files/<node_id>.jpg
   ▼
pipeline/src/frame_process.py   （进程 ②）
      REST :5000  /yolo_process（YOLOv8x-seg + 红色注视点检测）
```

### 仓库结构

```
├── assets/                        本 README 使用的论文插图（CC BY 4.0）
├── realtime-dialog/                  实时视频/语音层（Gemini Live）
│   ├── LiveAPI.py                 主脚本（WS:8080 + REST:29003）
│   └── frames/                    运行时帧缓存（自动生成）
└── pipeline/         感知-记忆-反馈层（论文主系统）
    ├── src/
    │   ├── trigger.py             触发 + 记忆 + 反馈主控管线（Flask:5001）
    │   ├── frame_process.py       YOLOv8x-seg 感知服务（Flask:5000）
    │   ├── viewpoint.py           红色注视点检测（HSV + 圆度过滤）
    │   ├── ablation_*.py          离线消融脚本
    │   └── experiment_files/      用户实验数据——未包含（见其 README）
    ├── memoryModule/
    │   ├── item_structure.py      AltCLIP 共享记忆（ObjectNode、find_or_create）
    │   └── cache/                 HF 模型缓存——自动下载（见其 README）
    ├── cropped_images/            物体裁剪图——未包含（见其 README）
    ├── detected_images/           调试快照——未包含（见其 README）
    ├── object_nodes.json          空记忆库（启动时重置）
    └── requirements.txt
```

### 未包含在本发布版中的内容

| 内容 | 原因 | 获取方式 |
|---|---|---|
| `src/yolov8x-seg.pt` | 模型权重 | `wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x-seg.pt -O pipeline/src/`（或由 ultralytics 自动下载） |
| `memoryModule/cache/` | 模型权重 | 首次运行自动从 HuggingFace 下载 |
| `src/experiment_files/` | 被试数据（IRB 伦理） | 通过论文联系作者 |
| `detected_images/`、`cropped_images/` | 被试数据（IRB 伦理） | 运行时自动生成 |
| Apple Vision Pro 客户端 app | 不在本发布版范围内 | — |

早期原型与备份快照（`LiveAPI_backup*.py`、`stream.py`、`server.py`、`trigger_1/2/3.py`、`trigger_no_attention.py`、`googleGemma/`）已从发布版中移除。

### 环境配置与启动

```bash
pip install -r realtime-dialog/requirements.txt          # LiveAPI 层
pip install -r pipeline/requirements.txt # 感知层

# 按依赖顺序启动三个进程：
cd realtime-dialog                      && python LiveAPI.py          # ① WS:8080 + REST:29003
cd pipeline/src         && python frame_process.py   # ② REST:5000
cd pipeline/src         && python trigger.py         # ③ REST:5001
```

离线消融实验（需要 `src/experiment_files/` 数据，未包含）：

```bash
cd pipeline/src
python ablation_gpt.py                    # → test*/results_gpt.json
python ablation_no_attention.py           # → test*/results_noatten.json
python ablation_no_memoryAndFeedback.py   # → test*/results_nomf.json
```

## 许可

`assets/` 中的插图来自论文，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。代码许可：发布前待补充。
