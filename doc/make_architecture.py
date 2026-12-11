"""Generates doc/architecture.excalidraw. Run from the repository root:

    python doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg

The .excalidraw file opens and edits at excalidraw.com; doc/architecture.svg is the rendered copy
shown in the README.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "agent-eval-reliability: how the measurements are produced",
    "Black arrows: data path.   Red dashed arrows: failure handling (throttling, spend cap, harness error).",
)

# row 2: simulation path
d.box("sel", 40, 300, 230, 110, "Task selection\n40 tasks, 20 per domain\nseed 20261211\ntau2 data, SHA-256 pinned",
      bg=BG_GRAY, size=14)
d.box("run", 360, 300, 230, 110, "Arm runner\n6 processes x 2 workers\nk trials per task\nresumable JSONL", bg=BG_GRAY, size=15)
d.box("tau2", 680, 280, 260, 150,
      "tau2-bench v2.0.0 orchestrator\n\nagent under test:\nllm_agent | router | guarded\nuser simulator + domain tools",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=15)
d.box("gw", 1030, 300, 230, 110, "Gateway (litellm patch)\n<= 8 requests in flight\nprompt cache, memo,\ncost ledger",
      bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
d.box("bed", 1350, 280, 220, 150, "Amazon Bedrock\nus-west-2\n\nHaiku 5.5 (agent)\nSonnet 4.6 (user sim)\nSonnet 5.5, Qwen3 (judges)",
      bg=BG_VIOLET, stroke=STROKE_VIOLET, size=14)

# row 3: measurement
d.box("planted", 40, 520, 230, 90, "Planted flaws\nedit a passing trace,\nreplay tools, re-score", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=14)
d.box("raw", 360, 520, 230, 90, "bench/raw/*.jsonl\nmessages, DB diff, usage,\njudgments", bg=BG_YELLOW,
      stroke=STROKE_YELLOW, size=14)
d.box("reward", 680, 520, 260, 90, "tau2 reward (ground truth)\nDB state match x\nrequired information", bg=BG_BLUE,
      stroke=STROKE_BLUE, size=14)
d.box("judge", 1030, 520, 230, 90, "Judges (Converse API)\n2 models x 2 modes\nx 5 repeats", bg=BG_GREEN,
      stroke=STROKE_GREEN, size=14)

# row 4: outputs
d.box("ana", 360, 730, 230, 100, "bench/analyze.py\npass^k, variance split,\nMDD, agreement,\npaired differences",
      bg=BG_GRAY, size=14)
d.box("res", 40, 730, 230, 100, "bench/results/*.json\nREADME tables\n(bench/render_readme.py)", bg=BG_YELLOW,
      stroke=STROKE_YELLOW, size=14)
d.box("ui", 40, 900, 230, 90, "FastAPI service\nstatic viewer at /\nstats + judge endpoints", bg=BG_GRAY, size=14)

# failure handling (row 1)
d.box("harn", 360, 110, 230, 90, "Harness error: trial kept\nwith reward None,\nrerun on resume", bg=BG_RED, stroke=RED,
      size=14)
d.box("cap", 680, 110, 260, 90, "Spend >= $35 summed over\nall processes: stop\nbefore the next call", bg=BG_RED,
      stroke=RED, size=14)
d.box("thr", 1030, 110, 230, 90, "Throttling or timeout:\nbackoff 2 s to 60 s,\nup to 10 tries", bg=BG_RED, stroke=RED,
      size=14)

# data path
d.arrow([(270, 355), (360, 355)], start="sel", end="run", label="tasks", label_at=(290, 330))
d.arrow([(590, 355), (680, 355)], start="run", end="tau2", label="trial", label_at=(612, 330))
d.arrow([(940, 355), (1030, 355)], start="tau2", end="gw", label="model call", label_at=(946, 330))
d.arrow([(1260, 355), (1350, 355)], start="gw", end="bed", label="Converse", label_at=(1268, 330))
d.arrow([(810, 430), (810, 520)], start="tau2", end="reward", label="end of\nconversation", label_at=(822, 452))
d.arrow([(680, 565), (590, 565)], start="reward", end="raw", label="reward", label_at=(605, 540))
d.arrow([(475, 410), (475, 520)], start="run", end="raw", label="append", label_at=(487, 452))
d.arrow([(360, 545), (270, 545)], start="raw", end="planted", label="passes", label_at=(286, 518))
d.arrow([(270, 590), (360, 590)], start="planted", end="raw", label="planted", label_at=(282, 594))
d.arrow([(540, 610), (540, 660), (1000, 660), (1000, 565), (1030, 565)], start="raw", end="judge",
        label="baseline runs 1-3 + planted flaws", label_at=(640, 666))
d.arrow([(1260, 565), (1400, 565), (1400, 430)], start="judge", end="bed", label="5 repeats", label_at=(1290, 540))
d.arrow([(1145, 610), (1145, 780), (590, 780)], start="judge", end="ana", label="judgments", label_at=(900, 786))
d.arrow([(420, 610), (420, 730)], start="raw", end="ana", label="traces", label_at=(432, 652))
d.arrow([(360, 780), (270, 780)], start="ana", end="res", label="JSON", label_at=(290, 754))
d.arrow([(155, 830), (155, 900)], start="res", end="ui", label="ui/data/", label_at=(167, 852))

# failure handling
d.arrow([(1100, 300), (1100, 200)], start="gw", end="thr", color=RED, dashed=True, label="throttled", label_at=(1108, 236))
d.arrow([(1190, 200), (1190, 300)], start="thr", end="gw", color=RED, dashed=True, label="retry", label_at=(1200, 236))
d.arrow([(1060, 300), (1060, 250), (870, 250), (870, 200)], start="gw", end="cap", color=RED, dashed=True,
        label="cap reached", label_at=(900, 254))
d.arrow([(720, 280), (720, 240), (540, 240), (540, 200)], start="tau2", end="harn", color=RED, dashed=True,
        label="exception", label_at=(600, 244))
d.arrow([(420, 200), (420, 300)], start="harn", end="run", color=RED, dashed=True, label="resume", label_at=(370, 236))

d.save("doc/architecture.excalidraw")
print("wrote doc/architecture.excalidraw")
