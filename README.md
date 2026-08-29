# Eye2Eye: Seeing Eye to Eye

**[简体中文](README.zh-CN.md)** | English

This repository contains the open-source implementation of the **Eye2Eye** prototype, an AR wearable AI assistant that shares the user's first-person perspective and proactively collaborates through joint attention, a revisable shared memory, and situated multimodal feedback.

<p align="center">
  <a href="https://youtu.be/ikJWvHAC5lY">
    <img src="https://img.youtube.com/vi/ikJWvHAC5lY/maxresdefault.jpg" alt="Eye2Eye demo video" width="80%">
  </a>
</p>
<p align="center"><i>▶ Demo video</i></p>

## About the paper

> **Seeing Eye to Eye: Enabling Cognitive Alignment Through Shared First-Person Perspective in Human–AI Collaboration**
> CHI 2026 · [Paper (DOI: 10.1145/3772318.3791059)](https://doi.org/10.1145/3772318.3791059)

<p align="center">
  <img src="assets/fig1_teaser.png" alt="Eye2Eye collaborative loop" width="90%">
</p>

### Motivation

Despite advances in multimodal AI, vision-based assistants remain inefficient collaborators. The paper identifies two key gulfs:

- **Communication gulf** — users must translate rich, parallel intentions into sequential verbal commands due to channel mismatch;
- **Understanding gulf** — AI struggles to interpret subtle embodied cues (where you look, what you touch).

Eye2Eye treats the **first-person perspective as a channel for human–AI cognitive alignment**, closing both gulfs with three interlocking components:

1. **Joint attention coordination** — the AI aligns its focus with the user's, inferred from gaze fixation and hand–object interaction, and makes its own focus transparent through multimodal feedback;
2. **Revisable memory (common ground)** — every encounter updates "object cards" (label, description, embeddings, interaction history), so shared understanding accumulates and self-corrects over time;
3. **Reflective situated feedback** — feedback is tailored to the situation (object recognition / error checking / knowledge recall / action planning) and delivered with the least interruptive effective modality, while user reactions feed back into memory.

<p align="center">
  <img src="assets/fig2_framework.png" alt="Eye2Eye framework overview" width="95%">
</p>
<p align="center"><i>Framework overview: a bidirectional cognitive loop between human and AI, mediated by joint attention, common ground, and situated feedback (paper Fig. 2).</i></p>

### Key mechanisms

**Attention trigger (paper §4.1).** High-level reasoning is triggered only when an interaction event is detected: (1) hand keypoints overlap with an object's detection box by at least 85%, or (2) the gaze fixation point remains on the same object for $\ge$ 6 seconds.

$$
\text{(manipulation)}\ \ \mathrm{overlap}(B_{\text{hand}}, B_o) \ge 0.85,
\qquad
\text{(fixation)}\ \ \exists\, o:\ g \in B_o \ \text{sustained for}\ T_{\text{fix}} \ge 6\,\text{s}
$$

**Object-card memory retrieval and updating (paper §4.2, Eq. 1).** When a new interaction occurs at time $t$, the system recognizes the current object $o_t$, encodes it into embeddings, and retrieves the most relevant object card from the stored set $O$ by cosine similarity (only candidates above a threshold $\lambda$ are considered), which is passed through the VLM $M$ to obtain a retrieved context $c_{mem}$:

$$
c_{mem} = M\Big( \arg\max_{o_i \in O,\ \mathrm{similarity}(o_t,\, o_i)\, >\, \lambda} \mathrm{similarity}(o_t,\, o_i) \Big)
$$

The retrieved context is fused with the situational state $c_{state}$ to form a contextualized interpretation $s_t$, after which the corresponding card entry is updated:

$$
s_t = M\big(i_t \mid c_{mem} + c_{state},\ P_s\big),
\qquad
o_t' = M\big(s_t \mid o_t\big)
$$

Rather than treating interaction history as a static log, object cards evolve over time: user reactions to AI responses are recorded as structured entries (success / failure / pending), enabling cognitive refinement.

<p align="center">
  <img src="assets/fig5_memory.png" alt="Memory unit structure" width="70%">
</p>
<p align="center"><i>The dynamic, self-correcting memory unit ("object card") structure (paper Fig. 5).</i></p>

### Evaluation

**User study.** 60 participants, 2,338 turn-level interaction records, analyzed with linear / generalized linear mixed-effects models (LME/GLMM). Compared with the baseline, Eye2Eye:

- **reduced error rate by ~58%** (β = −0.93, 95% CI [−1.31, −0.55], *p* < .001);
- **reduced interaction turns by 23%** in the procedural task (β = −0.26, *p* = .002), with cumulative error rates declining over time (−8.6% classification, −4.1% procedural);
- **improved collaboration experience** — significantly higher ratings on fluency (*p* = .022), copresence (*p* = .004), and performance trust (*p* < .001).

<p align="center">
  <img src="assets/fig8_performance.png" alt="Collaborative performance comparison" width="95%">
</p>
<p align="center"><i>Collaborative performance comparison between Eye2Eye and the baseline (paper Fig. 8).</i></p>

<p align="center">
  <img src="assets/fig9_subjective.png" alt="Subjective ratings" width="95%">
</p>
<p align="center"><i>NASA-TLX workload and collaboration experience ratings (paper Fig. 9).</i></p>

**Ablation study.** Three ablated pipelines were evaluated offline on real interaction segments from the user study:

- **Conditions**: *w/o-JA* (no joint attention), *w/o-CG-SF* (no common ground & situated feedback), *w/o-JA-CG-SF* (model-only baseline)
- **Analysis**: 2,880 ratings on 180 clips, analyzed with LME
- **Findings**: the full pipeline achieved the highest accuracy (EMM = 5.58) and usefulness (EMM = 5.25), significantly outperforming all ablated variants (*p* < .001)

<p align="center">
  <img src="assets/fig11_ablation.png" alt="Ablation ratings" width="95%">
</p>
<p align="center"><i>Accuracy and usefulness ratings across pipeline conditions (paper Fig. 11).</i></p>

---

## The codebase

The prototype runs on Apple Vision Pro + a GPU workstation, orchestrated as three cooperating processes:

<p align="center">
  <img src="assets/fig4_pipeline.png" alt="Technical pipeline" width="75%">
</p>
<p align="center"><i>Technical pipeline of the prototype (paper Fig. 4).</i></p>

```
Apple Vision Pro app (not part of this repo)
   │  WebSocket :8080 — b"IMG"+JPEG (with red gaze dot) / b"AUD"+PCM
   ▼
realtime-dialog/LiveAPI.py                (process ①)
   │  Gemini Live API voice dialog
   │  REST :29003  /getCurrentFrame  /getDialogueContext  /readWords
   ▼
pipeline/src/trigger.py   (process ③)
   │  attention/hand trigger (≥6s fixation or ≥85% hand-object overlap)
   │  CLIP shared-memory retrieval → GPT-4o feedback plan
   │  REST :5001  /feedback  /bbox  /files/<node_id>.jpg
   ▼
pipeline/src/frame_process.py   (process ②)
      REST :5000  /yolo_process  (YOLOv8x-seg + red gaze-dot detection)
```

### Repository layout

```
├── assets/                        figures used in this README (from the paper, CC BY 4.0)
├── realtime-dialog/                  real-time video/voice layer (Gemini Live)
│   ├── LiveAPI.py                 main script (WS:8080 + REST:29003)
│   └── frames/                    runtime frame cache (auto-filled)
└── pipeline/         perception–memory–feedback layer (paper system)
    ├── src/
    │   ├── trigger.py             trigger + memory + feedback pipeline (Flask:5001)
    │   ├── frame_process.py       YOLOv8x-seg perception service (Flask:5000)
    │   ├── viewpoint.py           red gaze-dot detection (HSV + circularity)
    │   ├── ablation_*.py          offline ablation scripts
    │   └── experiment_files/      user-study data — NOT included (see its README)
    ├── memoryModule/
    │   ├── item_structure.py      AltCLIP shared memory (ObjectNode, find_or_create)
    │   └── cache/                 HF model cache — auto-downloaded (see its README)
    ├── cropped_images/            object crops — NOT included (see its README)
    ├── detected_images/           debug snapshots — NOT included (see its README)
    ├── object_nodes.json          empty shared-memory store (reset at startup)
    └── requirements.txt
```

### What is NOT included in this release

| Item | Reason | How to obtain |
|---|---|---|
| `src/yolov8x-seg.pt` | model weights | `wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x-seg.pt -O pipeline/src/` (or let ultralytics auto-download) |
| `memoryModule/cache/` | model weights | auto-downloaded from HuggingFace on first run |
| `src/experiment_files/` | participant data (IRB) | contact via the paper |
| `detected_images/`, `cropped_images/` | participant data (IRB) | generated at runtime |
| Apple Vision Pro client app | out of scope of this release | — |

Early prototypes and backup snapshots (`LiveAPI_backup*.py`, `stream.py`, `server.py`, `trigger_1/2/3.py`, `trigger_no_attention.py`, `googleGemma/`) were removed from the release.

### Setup

```bash
pip install -r realtime-dialog/requirements.txt          # LiveAPI layer
pip install -r pipeline/requirements.txt # perception layer

# Start the three processes (in order):
cd realtime-dialog                      && python LiveAPI.py          # ① WS:8080 + REST:29003
cd pipeline/src         && python frame_process.py   # ② REST:5000
cd pipeline/src         && python trigger.py         # ③ REST:5001
```

Offline ablation experiments (require `src/experiment_files/` data, not included):

```bash
cd pipeline/src
python ablation_gpt.py                    # → test*/results_gpt.json
python ablation_no_attention.py           # → test*/results_noatten.json
python ablation_no_memoryAndFeedback.py   # → test*/results_nomf.json
```

## License

Figures in `assets/` are from the paper, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code license: TODO before publishing.
