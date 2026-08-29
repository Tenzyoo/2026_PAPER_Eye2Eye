# experiment_files/ — Participant Data (Not Public)

This directory holds the first-person perspective images and memory snapshots
recorded during our user study. **Due to IRB / ethics restrictions, these data
cannot be released publicly.**

## Expected structure

```
experiment_files/
└── test0 .. test18/          # one folder per trial
    ├── 2025-08-19_03-18-32.jpg   # trigger frames (timestamped first-person images)
    ├── P1_procedural.json         # participant memory snapshot used as fixed input
    ├── object_nodes.json          # memory state at the end of the trial
    ├── results_gpt.json           # ablation: GPT-4o only baseline
    ├── results_noatten.json       # ablation: no attention cues
    └── results_nomf.json          # ablation: no memory & feedback loop
```

## Format examples

Trigger frame filenames are timestamps (`YYYY-MM-DD_HH-MM-SS.jpg`).

`P1_procedural.json` maps a frame timestamp to the memory snapshot at that
moment (object nodes keyed by UUID):

```json
{
  "2025-08-19_03-18-32": {
    "d898bcdb-f2aa-4724-bd98-de54f3be63a9": {
      "node_id": "d898bcdb-f2aa-4724-bd98-de54f3be63a9",
      "label": "咖啡机水箱",
      "description": "一个咖啡机的水箱，附属于一台De'Longhi Magnifica S型咖啡机……",
      "last_known_bbox": { "xmin": 680.2, "ymin": 278.9, "xmax": 784.1, "ymax": 415.6 },
      "last_seen_image": "<base64 PNG of the cropped object>",
      "timestamp_created": "2025-08-19 03:18:28.716930+00:00"
    }
  }
}
```

`results_*.json` maps each trigger frame to the feedback generated under the
corresponding ablation condition:

```json
{
  "2025-08-19_03-18-32.jpg": {
    "success": true,
    "result": {
      "user_intent": "用户正在为咖啡机加水，准备使用机器制作咖啡……",
      "label": "咖啡机水箱",
      "feedback_plan": "请确保水箱已正确安装并注满清水……"
    }
  }
}
```

Researchers who need access for replication purposes may contact the authors.
