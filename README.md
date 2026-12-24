# HM Neuron Genzel

**Authors:**

- **Sachuriga S.** — Set up the whole processing pipeline initially.
- **Jill Gerritsen** — Tested and validated the whole processing pipeline.
- **Nick Abou** — Refined the DeepLabCut processing pipeline.

A batch-processing pipeline for rat hexmaze neuroscience experiments — from raw multi-camera video and Trodes ephys recordings all the way to spike-sorted, NWB-packaged sessions with place-field, Bayesian-decoding, theta/gamma, phase-precession and population-UMAP analyses, plus drive-integrity QC tooling.

> **Attribution** — `src/tracker/Video_LED_Sync_using_ICA.py` (Step 2), `src/tracker/join_views.py` (Step 3), and `src/tracker/TrackerYolov11.py` (Step 4) are based on and modified from [genzellab/HM_RAT](https://github.com/genzellab/HM_RAT). See [Tracker — Modifications from Original](#tracker--modifications-from-original).

---

## Table of Contents

1. [Overview](#overview)
2. [Directory Layout](#directory-layout)
3. [Setup](#setup)
4. [Data Layout](#data-layout)
5. [Running the Pipeline](#running-the-pipeline)
6. [Resource Monitoring](#resource-monitoring)
7. [Environment Variables — Full Reference](#environment-variables--full-reference)
8. [Pipeline Steps — Detailed Reference](#pipeline-steps--detailed-reference)
   - [Step 1 — Trodes DIO/Analog Export](#step-1--trodes-dioanalog-export)
   - [Step 2 — LED Sync (ICA)](#step-2--led-sync-ica)
   - [Step 3 — Multi-Camera Stitching](#step-3--multi-camera-stitching)
   - [Step 4 — YOLOv11 Tracker](#step-4--yolov11-tracker)
   - [Step 5 — Trial Plotting](#step-5--trial-plotting)
   - [Step 6 — Video Compression](#step-6--video-compression)
   - [Step 7 — Spike Sorting](#step-7--spike-sorting)
   - [Phy auto-curation (part of step 7)](#phy-auto-curation-part-of-step-7)
   - [Recompute Metrics after Phy curation (part 1 of step u, formerly step r)](#recompute-metrics-after-phy-curation-part-1-of-step-u-formerly-step-r)
   - [Step 8 — LFP + Motion + EMG-from-LFP](#step-8--lfp--motion--emg-from-lfp)
   - [Step d — DeepLabCut: export eye frames, then inference](#step-d--deeplabcut-export--inference)
   - [Step 9 — Cleanup](#step-9--cleanup)
   - [Step f — Fix .txt Unix Timestamps](#step-f--fix-txt-unix-timestamps)
   - [Step n — Node Analysis](#step-n--node-analysis)
   - [Step w — NWB Packaging](#step-w--nwb-packaging)
   - [Step u — Add Curated Units to NWB](#step-u--add-curated-units-to-nwb)
   - [Step v — Visualize NWB Units](#step-v--visualize-nwb-units)
   - [Step b — Bayesian Decoder + Video Overlays + Predictive-Coding Test](#step-b--bayesian-decoder--video-overlays--predictive-coding-test)
   - [Step m — Neural Population UMAP](#step-m--neural-population-umap)
   - [Step t — Drive Scan (QC)](#step-t--drive-scan-qc)
9. [Drive Coverage GUI](#drive-coverage-gui)
10. [Analysis Conventions (clocks, coordinates, gating)](#analysis-conventions-clocks-coordinates-gating)
11. [Standalone Utilities](#standalone-utilities)
12. [Tracker — How It Works](#tracker--how-it-works)
13. [Node Analysis — Computed Metrics](#node-analysis--computed-metrics)
14. [Metadata (RecordingMeta.xlsx)](#metadata-recordingmetaxlsx)
15. [Troubleshooting & Docs](#troubleshooting--docs)
16. [License](#license)

---

## Overview

The pipeline takes raw Trodes recordings (`.rec`) and 12-camera hexmaze video, and runs a configurable sequence of steps to produce:

**Behaviour / video tier**

- LED-synchronized behavioral timestamps via ICA (video clock ↔ ephys clock)
- A single stitched maze video and an annotated YOLOv11 tracking video + per-frame position CSV
- Per-trial metrics written back into a copy of `RecordingMeta.xlsx`
- Trial-level trajectory/speed/occupancy PDF reports (with decoded-position overlays once step b has run)
- DeepLabCut keypoint tracking of eye-camera close-ups
- Behavioral metrics from trial node sequences (hex maze graph analysis)
- Hardware-accelerated video compression (auto-probed NVENC/QSV/AMF/VAAPI/VideoToolbox with CPU fallback)

**Ephys tier**

- Spike sorting (MountainSort5 default / MountainSort4) via SpikeInterface, per tetrode, with automated good/mua/noise labels and Phy export for manual curation
- LFP extraction (1500 Hz, all 128 channels straight from the `.rec`), headstage IMU motion, sleep-scoring aids (theta/delta ratio, Buzsáki EMG-from-LFP)

**Integration / analysis tier (NWB)**

- One `.nwb` file per session: positions (rat / researcher / DLC keypoints), trials, LFP, curated units with waveforms + CellExplorer-style cell types
- Per-unit visualization PDFs: rate maps per trial, place fields, event-locked PETHs (trial start / goal arrival / bridge entry), spike–theta & spike–gamma phase coupling, theta–gamma coupling (PAC), classic phase precession on the linearised maze
- Population Bayesian position decoding (with prediction leads), decoded/spike overlays rendered onto the real behaviour video, and a predictive-coding control analysis
- Population-activity UMAP embeddings (Gardner et al. 2022 method) with rich behavioural colourings
- Raw-drive integrity scanning + a Qt "Drive Coverage" GUI for reconciling experiment spreadsheets against acquisition drives

---

## Directory Layout

```text
HM_Tracker_2025/
├── runner.py                  # cross-platform pipeline runner — the single source of truth
├── tracker_gui.py             # "genzeltracker" Qt GUI launcher (imports the menu from runner.py)
├── list_drive.py              # standalone drive-tree lister (debugging aid)
├── pyproject.toml             # package "genzeltracker" (extras: [mac], [gpu])
├── scripts/
│   ├── runner_unix.sh         # thin wrapper: exec python runner.py "$@"
│   └── runner_windows.bat     # thin wrapper: python runner.py %*
├── examples/
│   ├── hm_tracker_paths.example.txt   # config template
│   └── RecordingMeta.xlsx             # per-session metadata template
├── requirements/
│   ├── requirements.txt       # exact-version freeze (cu128), optional
│   ├── constraints.txt        # pip constraints
│   └── reproduce.yml          # minimal conda env (HM_neuron, python 3.13)
├── docs/                      # ERROR_REFERENCE, RecordingMeta_README, TROUBLESHOOTING*,
│                              # experiment protocol, media/
└── src/
    ├── tracker/               # steps 2–5: sync, stitching, YOLOv11 tracker, trial plotting
    ├── sorter/                # steps 7/8: sorting + Phy auto-curation, LFP/motion/EMG export,
    │                          # make_channel_map.py, Trodes reader
    ├── dlc/                   # step d: eye-frame export + DeepLabCut inference
    ├── node_analysis/         # step n: hex_maze_analysis.py (+ its own README)
    ├── nwb/                   # steps w/u/v/b/m: create_nwb, add_units, visualize_nwb,
    │                          # theta_events, decode_position, make_videos,
    │                          # predictive_coding, neural_umap, spike_metrics
    └── tools/                 # vcodec.py, gpuslot.py, scan_drive.py, scan_drive_gui.py
                               # (+ organize/reset/fix/find/summarize/prepare_meta/preprocess_check),
                               # node_list_new.csv, maze_roi.txt, define_maze_roi.py
```

---

## Setup

### 1. Environment

```bat
conda env create -f requirements/reproduce.yml
conda activate HM_neuron

:: Linux / Windows (full GPU pipeline, CUDA 12.8):
pip install -e ".[gpu]" --extra-index-url https://download.pytorch.org/whl/cu128

:: macOS (CPU subset: sync / plotting / node analysis / NWB analyses / GUI):
pip install -e ".[mac]"
```

Dependencies live in `pyproject.toml` (extras `[gpu]` / `[mac]`); installing also creates the **`genzeltracker`** GUI command and **`scandrive`** (the Drive Coverage GUI). Install **editable** (`-e`) — the repo is a script collection, and the GUI finds `runner.py` and `src/` in place.

> - `[gpu]` needs a CUDA-capable GPU and **CUDA 12.8** drivers (`torch==2.10.0+cu128` from the extra index).
> - `mountainsort4` builds isosplit5 from C++ — on Windows install *Microsoft C++ Build Tools* first.
> - `deeplabcut` ships its own torch pin that can conflict with this repo's; verify DLC in your env matches the version your model was trained with before running Step d inference.
> - The three numpy statements are intentionally distinct: `pyproject.toml` wants `numpy<2` (install-time), `requirements/requirements.txt` is a freeze of a working env, `constraints.txt` pins for legacy zarr. When in doubt, follow `pyproject.toml`.
> - If `conda env create` freezes, remove an existing env first (`conda env remove -n HM_neuron`).

### 2. External tools

| Tool | Purpose |
|---|---|
| [Trodes](https://spikegadgets.com/trodes/) (`trodesexport`) | `.rec` export: DIO, analog (IMU) |
| [FFmpeg](https://ffmpeg.org/) (+ffprobe) | Stitching, compression, drive-scan video checks |
| YOLOv11 weights (`.pt`) | Tracker detection model — see [Model](#model) |
| [Phy](https://github.com/cortex-lab/phy) | Checking / correcting the curation (between steps 7 and u) |

### 3. Path config (`hm_tracker_paths.txt`)

Copy the template to your Desktop (or point `HM_CONFIG_FILE` anywhere):

```bash
cp examples/hm_tracker_paths.example.txt ~/Desktop/hm_tracker_paths.txt
```

When the folder holding the `ip*` folders is named `Jacky_tetrodes`, the runner uses `~/Desktop/hm_tracker_paths_jacky.txt` instead (an `HM_CONFIG_FILE` other than the default Desktop file still wins). More such folders: `ROOT_CONFIGS` in `runner.py`.

Format: `KEY=VALUE` lines, `#` comments; whitespace around `=` tolerated. **Every key is exported into the environment** for child steps; the same file is also passed via `--config` to the sorter (which parses its own keys from it). Recognised keys:

```text
# tool paths
FFMPEG_CMD=C:\path\to\ffmpeg.exe          # auto-repaired to system ffmpeg if the path is stale
ONNX_WEIGHTS_PATH=C:\path\to\weights.pt   # YOLOv11 model (step 4)
TRODES_EXPORT_CMD=C:\path\to\trodesexport.exe

# LED sync (step 2)
SYNC_START_SEC=45        # skip this many s before locating the LED (0 = off)
SYNC_LED=auto            # auto | red | blue
SYNC_ANCHOR=auto         # auto | pc | led   (absolute anchor of the corrected clock)
SYNC_MAX_SLOPE_DEV=2e-4  # refuse fits whose clock-rate ratio is off by more (0.7 s/h)
SYNC_ALLOW_BAD=0         # 1 = write outputs even when the sync QC fails
SYNC_LEGACY=0            # 1 = old index-paired regression (reproduces pre-fix outputs)

# DeepLabCut (step d)
DLC_CONFIG_PATH=         # path to the trained project's config.yaml; blank = export-only
DLC_SHUFFLE=2
DLC_CROP_CM=40           # box (cm) cut around the rat -> collected_frames_crop.mp4 (+ _crop_sr.mp4)
DLC_CROP_SCALE=1         # 1 = camera's own scale (106 px, no enlarging); 4 = 424 px
DLC_CROP_SR=1            # also write the super-resolved video (Real-ESRGAN, needs PyTorch); 0 = off
DLC_SR_MODEL=            # realesr-general-x4v3.pth; blank = downloaded once into models/
DLC_VIDEO=crop           # video DeepLabCut analyzes: crop (real pixels) or sr

# NWB (written at the end of step 4)
NWB_RAT_NR=1             # fallback only — RecordingMeta.xlsx Rat_ID wins

# spike sorting (step 7) — global
SORTER=mountainsort5     # or mountainsort4
FREQ_MIN=600
FREQ_MAX=8000
DETECT_THRESHOLD=5
DETECT_SIGN=0            # -1 neg, 0 both, 1 pos
SHARED_NOISE_COMPONENTS=0  # 2 = also remove interference a reference cannot (see step 7)
ARTIFACT_BLANKING=0        # 1 = zero large artifacts before sorting (see step 7)

# spike sorting — per rat (RAT token matched as a prefix of the recording name)
BAD_CHANNELS_RAT1=0 1 2 3 NT8ch1 NT8ch2   # interpolated (50 µm radius)
REF_CHANNEL_RAT1=NT17ch1                  # referenced before the global median CAR
EEG_TETRODES_RAT1=NT1 NT32                # whole tetrodes dropped before sorting
SLEEP_CHANNELS_RAT1=cortex:NT28 sr:NT10 pyr:NT5   # sleep-scoring tetrode roles (step 8)
```

Channel ids accept plain 0-based numbers (`0`–`127`) or tetrode notation `NT<t>ch<c>` — `channel = (t−1)×4 + (c−1)`; 32 tetrodes × 4 channels (see the [NT mapping table](#tetrode-nt-channel-mapping)).

---

## Data Layout

The runner expects input/output folder pairs named `ipN` / `opN` inside the target directory:

```text
data_root/
├── ip1/    ← raw input (.rec, eye??_*.mp4 + .meta, *RecordingMeta.xlsx)
├── op1/    ← processed output (created if missing)
├── ip2/
└── op2/
```

- **Parallel steps** (`1 e 2 3 4 5 8 d n`) process each `ipN → opN` pair in its own worker.
- **Sequential steps** (`7 9 f w u v b m t`) run at master level after all workers finish — steps `7 9 f u v b m` loop one folder at a time; steps `w` and `t` run **once over the whole root**. Steps u/v/b/m also accept **session-date folders** (`YYYYMMDD/` whose name appears in a file inside them) as targets — the layout used on the processed network share.
- **Step 6** (compression) is always pulled out and runs **last**, over every top-level `.mp4` of every `op*` folder.

### Tree mode (renamed / grouped session folders, e.g. the share)

A root **without `ip*` folders** — e.g. the processed share, where each session's op folder was renamed and grouped as `task/<rat>_<id>/<YYYYMMDD>/` — is searched for session folders instead (up to `TREE_DEPTH`, default 4 levels): a folder holding a session `*.nwb`, or named `YYYYMMDD` and holding a file with that date in its name, or a top-level `op*`. Output folders (`LFP_Output`, `visualization`, `decoding`, `*_sorting_output`, backups, …) are never searched, so this takes only a few directory listings even on a network drive.

```text
task/                          ← python runner.py <...>/task
├── rat5_491390/
│   ├── 20260630/              ← session: Rat5_20260630.nwb, LFP_Output/, ...
│   └── 20260701/
└── rat6_491391/
    └── ...
```

The per-session steps **`l u v b 5 m`** then run as **parallel jobs, one per session** (`runner.py --post-job <op> <steps> <config>`), each running its steps in the order `l → u → v → b → 5 → m` (the LFP before the theta pages; units before everything that reads them; the decode before `plot_trials`, which overlays it). Step 5 takes the session folder as its input folder too. Step `c` and the NWB refresh (`w`) still run one folder at a time over the found folders; steps that read the raw recordings (`1 2 3 4 7 8 9 d n`) are skipped with a notice. A root **with** `ip*` folders runs exactly as before.

Jobs start while fewer than `POST_JOBS` run (default `auto`: half the CPU cores, one job per 12 GB RAM, at most 6), `LAUNCH_GAP` s apart, only while CPU / GPU / RAM are under `MAX_CPU` / `MAX_GPU` / `MAX_MEM`, and only when the job's expected output fits on the disks it writes to (see [Disk guard](#disk-guard)). Every `MONITOR_SECONDS` (30) a status block shows the machine and each job:

```text
[MON 14:02:31] CPU 54% | MEM 61% (19.5/32 GB) | GPU 0% | net in 41.2 out 3.0 MB/s | DISK 212.4 GB free | 3 running, 30 queued, 7 done (0 failed)
    Rat5_20260630                step b    12.3 min    4.1 GB
    Rat5_20260701                step v     3.0 min    1.2 GB  PAUSED (disk)
    next start waits: MEM 70% > 65%
```

One log per session goes to `<tmp>/hm_post/<run time>/<session>.log` (`POST_LOG_DIR` to change), with a `summary.csv`; the failed sessions are listed at the end. Ctrl-C stops the running jobs (and the step each is in). Run it on any machine that mounts the share, e.g. on Windows:

```bat
set HM_STEPS=lvb5m
python runner.py "\\genzel.z.science.ru.nl\genzel\Rat\HM\Rat_HM_Neuron\task"
```

---

## Running the Pipeline

### GUI

```bash
genzeltracker
```

The Qt window imports the step menu straight from `runner.py` (GUI and CLI can never disagree) and launches `runner.py` with `HM_STEPS` set. Left half: what to run; right half: the session jobs and the log (drag the bar between them).

- **Data** — the data root (type it, **Browse…**, drop a folder onto the window, or pick an earlier root from the drop-down) and the config file. The line below the root says what was found: `ip*` folders (ipN → opN pairs) or a session tree.
- **Steps** — a preset, or tick the steps yourself (the preset then reads *Custom*). Steps are grouped and carry short names; hover a step for the runner's full description. Step l's *check only (dry run)* box appears while step l is ticked, and step d's *also write the super-resolved video* box while step d is ticked (it overrides `DLC_CROP_SR` from the config file).
- **Session tree** — only shown for a root without `ip*` folders (see below).
- **Options** (folded) — the CPU / GPU / memory limits and *each worker in its own terminal window*.
- **Run** (also Ctrl+Return; Cmd+Return on the Mac) / **Stop** (asks first). The line below says what Run will do, or what is still missing; when a run ends it shows the result and the taskbar / Dock icon flashes.
- **Log** — follows the output only while you are at its bottom, so you can scroll up during a run; **Save log…** writes it to a file.

The window remembers the folders, preset, options and its size between launches.

| Preset | Steps |
|---|---|
| **Maze** | |
| Tracker implanted (Video process + ephys) | `12345678d` |
| Tracker non-implanted (Video process, no ephys) | `23456d` |
| Retrack | `3456d` |
| LED Sync + stitch + track | `234` |
| After manual curation (Maze) | `wuvbm` |
| **Sleep** | |
| Prepare sleep scoring and spike sorting | `178` |
| Prepare sleep scoring only | `18` |
| Prepare spike sorting only | `17` |
| After manual curation (Sleep) | `wu` |
| **Other** | |
| NWB packaging (nwb + units + visualise) | `wuv` |
| Analysis (decode / UMAP) | `nbm` |
| Spike sorting (+ Phy auto-curation) | `7` |
| Auto-curate existing Phy exports | `a` |
| Full pipeline | `123456789wuvnbmt` |
| **Session tree (e.g. the share)** | |
| Fix NWB LFP — check only (dry run) | `l` + step l dry run |
| Fix NWB LFP only (no figures) | `l` |
| Fix NWB LFP + remake theta pages | `lv` |
| Remake figures (visualise / decode / plots / UMAP) | `vb5m` |
| After manual curation (session tree) | `wuvb5m` |

For a data root **without `ip*` folders** (e.g. the share's `task` folder) the runner works in [tree mode](#tree-mode-renamed--grouped-session-folders-eg-the-share). The **Session tree** card sets how many sessions run at once (`auto` or a number; it wins over `POST_JOBS` in the config); **Find sessions** lists the session folders it will process. **Only failed of a run…** takes a run's `summary.csv` (in `<tmp>/hm_post/<run time>/`) and limits the next Run to that run's sessions that are not `ok` (failed, interrupted, not started); **All sessions** goes back to every session below the data root. While it runs, the **Session jobs** panel shows the machine's load (CPU / RAM / GPU / network), a sessions-done bar (failed ones named) and each running job's step, time and memory; **Open logs folder** opens the folder with every session's full log. **Stop** also ends the processes the runner started (its current step, the session jobs); worker terminal windows keep running, as before.

### CLI

```bash
python runner.py /path/to/data_root          # interactive step prompt
HM_STEPS=uvbm python runner.py /path/to/data_root   # non-interactive
scripts/runner_unix.sh /path/to/data_root    # thin wrappers (PYTHON env picks the interpreter)
scripts\runner_windows.bat "C:\path\to\data_root"
```

The interactive menu:

```text
[1] Trodes Export (DIO + Analog/IMU)
[2] Sync Script
[3] Stitching
[4] Tracker (+ fix .txt timestamps + write/refresh the session NWB: behaviour/trials)
[5] Plotting
[6] Compression (always runs LAST, over all op folders)
[7] Sorting + clock QC/repair + Phy auto-curation (recluster + cut + label; sorted ones are curated again)
[8] LFP + Motion (IMU Accel) + EMG-from-LFP + sleep NWB
[l] Rewrite the NWB LFP from the old LFP_Output export (5 Hz stubs / 30 kHz stamps; at LFP_OUTPUT_RATE)
[d] deeplabcut (extract eye frames + run DLC inference -> keypoints in CSV)
[9] Cleaning
[n] Node Analysis
[u] Curated Units -> NWB: recompute metrics after Phy curation + waveforms (runs after 4)
[v] Visualize NWB units (summary + per-unit rate-map PDFs; runs after u)
[b] Bayesian position decoder + spikes/decoded-on-video overlays per session (good and good+mua)
[m] Neural population UMAP per session (good & good+mua, all + pyramidal-only; Gardner et al. 2022)
[t] Drive scan (videos playable + ephys has pre/task/post + non-zero .rec)
```

Type any combination (order irrelevant — execution order is fixed: parallel workers `1→e→2→3→4→5→8→d→n`, then sequential `7→9→f→w→l→u→v→b→m→t`, then `6` last; in [tree mode](#tree-mode-renamed--grouped-session-folders-eg-the-share) `l u v b 5 m` run per session as parallel jobs). A stray `s` is ignored with a notice — the cross-session summary moved to the HM_Rat_Analysis repo. The old step `r` is part of step `u` now; an `r` in an old preset or `HM_STEPS` string runs step `u`. Step `c` (continue after sorting) was removed; a `c` is ignored with a notice (a sort that crashed before its Phy export has no `phy_export/`, so re-running step 7 sorts it again). Step `a` (auto-curate existing Phy exports) is part of step 7 now; an `a` runs step 7.

Each parallel worker opens its **own terminal window** by default (`runner.py --worker <ip> <op> <steps> <marker> <workers side by side>`); the master polls a `<tmp>/hm_worker_<name>.done` marker. Set `WORKER_WINDOWS=0` to run workers as background threads logging to `<tmp>/hm_worker_<name>.log`. Workers are launched `LAUNCH_GAP` (20 s) apart.

> Closing a worker's terminal before it finishes means its `.done` marker is never written — the master waits forever. Kill and re-run instead.

---

## Resource Monitoring

Before each worker launch, the master checks system load (psutil for CPU/RAM, `nvidia-smi` for GPU — each reads as 0% when unavailable, so the gate never blocks on missing tools). If any threshold is exceeded it waits `WAIT_SECONDS` and rechecks.

| Env var | Default | Meaning |
|---|---|---|
| `MAX_CPU` | 90 | max CPU % |
| `MAX_GPU` | 90 | max GPU % (`nvidia-smi`) |
| `MAX_MEM` | 65 | max RAM % |
| `WAIT_SECONDS` | 30 | pause between rechecks |
| `LAUNCH_GAP` | 20 | seconds between worker launches |
| `DISABLE_RESOURCE_CHECK` | 0 | `1` skips the gate entirely |
| `POST_JOBS` | auto | tree mode: sessions run at once (`auto` = min(cores/2, RAM/12 GB, 6)) |
| `N_JOBS` | auto | worker processes of one step (`auto` = fitted to this computer, see [below](#worker-processes-n_jobs)) |
| `MONITOR_SECONDS` | 30 | tree mode: interval of the status block |
| `MIN_FREE_GB` | 20 | disk guard: space always kept free on each disk the jobs write to |
| `JOB_DISK_GB` | — (rules of thumb) | disk guard: expected output of one job in GB |

In tree mode the same gate decides when the next session job may start (without blocking the jobs already running), and the status block shows CPU, RAM, GPU, network traffic (the share is read over the network), the free space of the fullest disk the jobs write to, and each job's step, run time and memory.

### Worker processes (n_jobs)

The steps that split their work over worker processes — step 7's `processed_binary/` (filtering, referencing, shared-noise removal), post-sorting analysis and Phy auto-curation, step 8's LFP, step u — take as many as fit the computer they run on (`src/tools/machine.py`), instead of a fixed 1 or 4:

- **CPU:** all cores but one (two from 16 cores on), so the desktop still responds.
- **RAM:** the workers of a step may take half the RAM together, at 1 GB a worker (2 GB for the LFP).
- **Sharing:** jobs the runner runs side by side (the `ip*`/`op*` workers; the session jobs of tree mode) each get an equal share, so together they fill the machine once.

On the lab PC (20 cores, 64 GB) a step that runs alone gets 18 workers, and each of 5 session jobs gets 4. The runner prints it at the start (`[MACHINE] 20 CPU cores | 64 GB RAM | N_JOBS=auto -> 18 worker process(es) …`), and `python src/tools/machine.py` shows the numbers for any computer. `N_JOBS=<number>` in `hm_tracker_paths.txt` makes every step use exactly that many (e.g. when a step runs out of memory); `AUTO_CURATE_JOBS=<number>` does so for the Phy auto-curation only, `PREPROCESS_JOBS=<number>` for writing `processed_binary/` only.

`processed_binary/` used to be written by 1 worker (more than one crashed on Windows while the raw data was held in memory; it is read from the files now). The file is the same for any number of workers — the 1 s chunks are the same, only who computes them changes — and should the worker processes fail, the write starts again with 1. A recording that is still held in memory (an old `.dat` with an unexpected layout) always gets 1. `PREPROCESS_JOBS=1` is the old behaviour.

The sort itself (step 7, MountainSort) handles every tetrode on its own, so several tetrodes are sorted side by side, each in a plain worker process (`SORT_JOBS`, default `auto`; not joblib/loky, inside which MountainSort4 cannot start its own processes): as many as there are cores, as fit in half the RAM (MountainSort4: 4 GB a sort; MountainSort5: twice one tetrode of the recording, which it holds in RAM) and, for MountainSort4, as its temporary files fit on the disk (1.5 × one tetrode as float32 each — ~14 GB for a 5.6 h recording — with 20 GB kept free). On the lab PC that is 7 tetrodes at a time with MountainSort4. Should it fail, the tetrodes are sorted again one after the other; `SORT_JOBS=1` is the old behaviour.

**A stopped sort does not write `processed_binary/` twice.** Once the last sample is on disk, step 7 puts a note in the folder (`processed_binary/write_complete.json`: the raw files with their size, the channel settings, the filter, the shared-noise setting). When step 7 runs again on a recording that has no `phy_export/` yet, a `processed_binary/` with that note, made with today's settings and with every sample still on disk, is used again (`Using the processed_binary/ of an earlier, unfinished run again`) and only the sorting and what follows is redone; anything else is deleted and written anew, as before. Delete the folder to have it rebuilt.

### Disk guard

Parallel jobs that write at the same time must not fill a disk (`src/tools/disk_guard.py`). Watched are the disk of each job's folders and the disk of the temporary folder (step `l` works on local copies there, also when the sessions are on the share).

1. **Before a job starts**, its expected output must fit: `free − what the running jobs still have to write − MIN_FREE_GB ≥ expected output`. A job that does not fit waits (`[WAIT] DISK …` for workers, `next start waits: DISK …` in tree mode) until running jobs have finished or space was freed up.
2. **While jobs run**, the free space is checked every few seconds. Below `MIN_FREE_GB` the newest job is paused (one more at each check) and the oldest keeps running, so it can finish and delete its temporary files; below half of it every job is paused. Paused jobs go on, oldest first, once 1.5 × `MIN_FREE_GB` is free again (`[TREE] pause …` / `resume …`, `PAUSED (disk)` in the status block). A paused job is frozen, not stopped: nothing is lost.

At the start of the parallel jobs the runner says what it expects, one `[DISK]` line per disk (`3 job(s) expect to write ~310.0 GB; 223.9 GB can be used … — not enough for all: the last jobs wait until space is freed up`).

The expected output is a rule of thumb from the size of the inputs (worker: the `.rec` and the camera videos — Trodes export 10 % of the `.rec` (DIO + analog; with `-raw` in the runner's `TRODES_EXPORT_FLAGS` a full second copy of the `.rec` on top), `stitched.mp4` and the tracker video each as large as the camera videos, LFP 15 % of the `.rec`; session job: step `l` twice the NWB plus twice the LFP export in the temporary folder, a few GB for `u` / `v` / `b`). Set `JOB_DISK_GB` to use one number per job instead. Pausing needs `psutil`; workers run with `WORKER_WINDOWS=0` cannot be paused (the check before each launch still applies). `DISABLE_RESOURCE_CHECK=1` switches the disk guard off too.

In the GUI: the **Disk space** card shows the free space of the data root's and the temporary folder's disk (red when below the limit) and has the **Parallel jobs keep free** box (it wins over `MIN_FREE_GB` in the config file). During a run the **Disk guard** box above the log shows the runner's forecast, the job that waits for room and the paused jobs (orange; red when every job is paused or one job cannot fit), in both modes; pause / resume also show in the status bar.

---

## Environment Variables — Full Reference

Everything in `hm_tracker_paths.txt` is exported as env; these can also be set directly in the shell.

| Variable | Default | Used by |
|---|---|---|
| `HM_STEPS` | — (interactive) | runner: non-interactive step selection (set by the GUI) |
| `HM_CONFIG_FILE` | `~/Desktop/hm_tracker_paths.txt` | runner + export_lfp: config location |
| `WORKER_WINDOWS` | 1 | runner: 0 = background-thread workers |
| `MAX_CPU` / `MAX_GPU` / `MAX_MEM` | 90 / 90 / 65 | resource gate |
| `WAIT_SECONDS` / `LAUNCH_GAP` | 30 / 20 | resource gate / launch pacing |
| `POST_JOBS` | auto | tree mode: parallel session jobs |
| `N_JOBS` | auto | [worker processes](#worker-processes-n_jobs) of one step: `auto` = fitted to this computer's cores and RAM; a number = exactly that many |
| `PREPROCESS_JOBS` | auto | step 7: worker processes that write `processed_binary/` (a number wins over `N_JOBS`; `1` = one worker, as it was) |
| `SORT_JOBS` | auto | step 7: tetrodes sorted side by side (`auto` = what the cores, the RAM and the temporary disk space allow; `1` = one after the other, as it was) |
| `TREE_DEPTH` | 4 | tree mode: levels searched for session folders |
| `HM_SESSIONS_FILE` | — (all sessions) | tree mode: a text file, one session folder per line; only those run, no tree walk (set by the GUI's "Only failed of a run…") |
| `MONITOR_SECONDS` | 30 | tree mode: status-block interval |
| `MIN_FREE_GB` | 20 | [disk guard](#disk-guard): GB kept free on each disk the parallel jobs write to (`HM_MIN_FREE_GB`, set by the GUI, wins) |
| `JOB_DISK_GB` | — (rules of thumb) | [disk guard](#disk-guard): expected output of one parallel job in GB |
| `POST_LOG_DIR` | `<tmp>/hm_post` | tree mode: per-session logs + `summary.csv` |
| `CLEAR_SLEEP_IP` | 1 | empty a sleep (pre/post) ip folder as soon as its `processed_binary/` is complete and its LFP is in the NWB (step 7 does it before the sorting; checked again at the end of a run with step 7 or 8); `0` = never |
| `LFP_OUTPUT_RATE` | 1500 | step 8 export rate; step l writes the NWB LFP at it |
| `LFP_FIX_DRY_RUN` | 0 | step l: 1 = verify on local copies, change nothing |
| `DISABLE_RESOURCE_CHECK` | 0 | 1 disables the gate |
| `FREQ` | 30000 | step 2: Trodes DIO sample rate (`-f`) |
| `SYNC_START_SEC` | 45 | step 2: LED detection skip window (0 = off) |
| `SYNC_LED` | auto | step 2: auto \| red \| blue |
| `SYNC_DEBUG` | — | step 2: 1 = per-video debug output (`sync_debug/`) |
| `SYNC_ANCHOR` | auto | step 2: corrected-clock anchor — auto \| pc \| led |
| `SYNC_MAX_SLOPE_DEV` | 2e-4 | step 2: QC limit on the clock-rate ratio (ppm/1e6) |
| `SYNC_ALLOW_BAD` | 0 | step 2: 1 = write outputs despite a failed sync QC |
| `SYNC_LEGACY` | 0 | step 2: 1 = old index-paired regression, no QC |
| `FFMPEG_CMD` | PATH `ffmpeg` | steps 3/6, vcodec, scan_drive |
| `FFPROBE_CMD` | sibling of `FFMPEG_CMD` | step 6 probe, scan_drive |
| `FFMPEG_VCODEC` | auto-probe | vcodec: force an encoder (e.g. `libx264`) |
| `FFMPEG_HWACCEL` | off (software) | vcodec: decode acceleration for stitching (`auto` probes) |
| `NVENC_SLOTS` | measured | gpuslot: override NVENC session limit |
| `NVENC_SLOT_TIMEOUT` | 1800 | gpuslot: wait for a GPU slot before CPU fallback |
| `NVENC_SLOT_DIR` | `<tmp>/hm_tracker_gpu_slots` | gpuslot: slot/cache dir |
| `ONNX_WEIGHTS_PATH` | — | step 4: YOLO weights |
| `TRACK_MODE` | cameras, when the 12 eye videos and both models are there, else stitched | step 4: `cameras` = on the 12 eye videos |
| `RAT_OUTLINE_PATH` | — | step 4, cameras: outline detector (.pt) |
| `KEYPOINT_MODEL_PATH` | — | step 4, cameras: folder with `keypoints.json` |
| `KEYPOINT_MODELS` | 1 | step 4, cameras: how many of its networks vote |
| `TRODES_EXPORT_CMD` | — | step 1 binary |
| `DLC_CONFIG_PATH` | — (inference skipped) | step d part 2 |
| `DLC_SHUFFLE` | 2 | step d part 2 |
| `DLC_CROP_CM` | 40 | step d part 1 |
| `DLC_CROP_SCALE` | 1 (no enlarging; 4 = 424 px) | step d part 1 |
| `DLC_CROP_SR` | 1 (0 = no super-resolved video) | step d part 1 |
| `DLC_SR_MODEL` | — (auto-download to `models/`) | step d part 1 |
| `DLC_VIDEO` | crop (`sr` = super-resolved) | step d part 2 |
| `NWB_RAT_NR` | 1 | step 4 NWB fallback rat number |
| `DECODE_FOLDS` | 1 | step b: visualisation-track folds |
| `DECODE_CV_FOLDS` | 5 | step b: held-out accuracy folds |
| `DECODE_LEADS` | `0 1 3` | step b: prediction leads (`""` disables multi-lead mode) |
| `DECODE_VIDEO` | 1 | step b: 0 disables both video overlays |
| `DECODE_VIDEO_LEADS` | `0 1 2 3` | step b: leads on the decoded video |
| `PREDICTIVE_CODING` | 1 | step b: 0 disables the control analysis |
| `PC_CV_FOLDS` / `PC_SHUFFLE` | 5 / 8 | predictive-coding folds / shuffle nulls |
| `PYTHON` | python3/python | scripts/runner_unix.sh interpreter override |

Sorter keys (`SORTER`, `FREQ_MIN/MAX`, `DETECT_*`, `BAD_CHANNELS_<RAT>`, `REF_CHANNEL_<RAT>`, `EEG_TETRODES_<RAT>`, `SLEEP_CHANNELS_<RAT>`) are read from the `--config` **file** by the sorter/LFP steps, not from env.

---

## Pipeline Steps — Detailed Reference

### Step 1 — Trodes DIO/Analog Export

**Script:** `trodesexport` (external). Per `.rec` in `ip`:

```bash
trodesexport -dio -analogio -rec <file.rec>
```

Exports DIO TTL events (LED sync pulses) and analog (headstage IMU) channels — into subfolders next to the `.rec` (`<stem>.DIO/`, `<stem>.analog/`, …). Required before step 2 (sync), and before step 8, whose motion trace reads `<stem>.analog/`. Skipped with a warning if the binary path doesn't resolve.

Step e (Trodes `exportLFP` + another analog export) is retired: step 8 builds the LFP for all 128 channels from the `.rec` itself, and its analog export duplicated this step's. An `e` in an old preset or `HM_STEPS` string (e.g. `e8`) runs step 1 instead.

There is no `-raw` export any more: steps 7 (sorting) and 8 (all-channel LFP, EMG fallback) read the 30 kHz wideband lazily from the `.rec` via SpikeInterface (`src/sorter/trodes_rec.py`, neo ≥ 0.14.5), which saves a second full copy of the data (~27 GiB per recording hour). The reader reproduces `trodesexport -raw` sample for sample: it fixes the Intan chip-interleaved channel order (our headers say `chanPerChip="0"`, so neo alone mislabels the channels), subtracts the `rawRef` channel with int16 saturation, and fills dropped-packet gaps of ≤ 100 packets by linear interpolation exactly as `trodesexport -interp 100` (the default) does — larger gaps are spliced shut, as in the export, with a warning. A `<X>_merged.rec` replaces its `<X>.rec`. Old sessions that still have `<stem>.raw/` but no `.rec` keep working. Check a session with `python src/sorter/trodes_rec.py <file.rec> <file.raw_group0.dat>`. Only step 7 keeps the `rawRef` subtraction; step 8 reads the `.rec` with `apply_raw_ref=False`, so the LFP and EMG are single-ended.

### Step 2 — LED Sync (ICA)

**Script:** `src/tracker/Video_LED_Sync_using_ICA.py`

```bash
python src/tracker/Video_LED_Sync_using_ICA.py -i <ip> -o <op> -f 30000 \
       --start-sec 45 --sync-led auto [--debug]
```

Aligns the video timeline to the Trodes clock via the blinking sync LED in each eye camera:

1. **LED localization** per `*eye*.mp4` — max frame-difference region (top 100 px ignored), 16×16 crop.
2. **FastICA** (3 components, seeded) on the crop luminance + KMeans ON/OFF → blink train.
3. **Component classification** — red blinks at 0.5 Hz, blue at 2.5 Hz (frequency within 10 %, duty cycle near 0.5; assumes 30 fps).
4. **Clock fit** of blink times against the DIO TTL edge trains (`Din1` = blue, `Din2` = red; recursive multi-pattern `.dat` discovery) maps every frame timestamp onto the ephys clock (`src/tracker/sync_fit.py`). Blinks are paired with DIO edges **by time**, not by order: a whole-hour clock difference is removed, the blink–edge offset is tracked modulo the LED period in 30 s windows and unwrapped, a line is fitted (slope = camera/Trodes clock-rate ratio), and every blink is paired with the edge that line predicts. The old fit paired edge *k* with blink *k*, so one missed or extra blink tilted the slope — Rat5_20260630 came out 0.75 % fast (behaviour drifting ~27 s/h against the spikes) with no warning. `--legacy-sync` / `SYNC_LEGACY=1` reproduces it.
5. **Anchor.** Periodic LED trains fix the clock offset only up to whole LED periods, so the corrected clock keeps the camera-clock anchor at the first detection frame (as before) and moves it by the LED-measured sub-period offset when that is unambiguous (`--sync-anchor auto`, default; `pc` = never, `led` = always).
6. **QC gate** — the run **stops without writing** (exit 2) if the clock-rate ratio is off by more than 200 ppm (`--max-slope-dev`, 0.7 s/h; two crystals differ by tens of ppm), the median / 95th-percentile pair residual exceeds 1 / 2 frames, any 5-min segment is offset by more than a frame (a camera-clock jump), fewer than 80 % of blinks/edges pair up, or the two LEDs disagree on the rate. `--allow-bad-sync` / `SYNC_ALLOW_BAD=1` writes anyway. Every run writes **`sync_qc.json`** (rate in ppm, residuals, pairing fractions, anchor decision, and the slope the old index-paired fit would have given).
7. **Outputs (op):** `stitched_framewise_ts.csv` (*Corrected Time Stamp*) and `stitched_framewise_seconds.csv` (*Seconds From Creation* — **the master session clock**, see [Analysis Conventions](#analysis-conventions-clocks-coordinates-gating)).

Options & rescue knobs: `--start-sec`/`SYNC_START_SEC` skips the first N s for detection only (LED often repositioned early; per-frame output still covers everything); `--sync-led`/`SYNC_LED` forces a colour (auto = prefer blue, fall back red); manual overrides in **ip**: `led_crop_override.txt` (`filename, x, y`) and `led_ica_override.txt` (`filename, color, component`); `--debug`/`SYNC_DEBUG=1` writes `sync_debug/` diagnostics (localization/crop/ICA PNGs + CSVs) *before* the sync stage so they survive failures. Videos with no detectable LED are parked in `<ip>/temp_no_led/` during the run and restored after (an aborted run can leave them there).

### Step 3 — Multi-Camera Stitching

**Script:** `src/tracker/join_views.py`

```bash
python src/tracker/join_views.py <ip> [-n 12] [-g 'eye??_*.mp4'] [-c libx264] [-d 60] [-D]
```

Stitches the 12 `eye??_*.mp4` views into one canvas: 2 rows × 6 columns, per-view crop 104 px horizontal / 91 px vertical (600×800 source frames), bottom row hflip+vflip, ~2352×1424 16-px-aligned canvas at 30 fps → **`stitched.mp4` written into the ip folder** (step 4 looks for it there). `-d N` stitches only the first N seconds to `stitched_<N>s.mp4` (benchmarking; never clobbers a finished stitch). `-D` prints the ffmpeg command without running.

Encoding is delegated to **`src/tools/vcodec.py`**: it probes *real encodes at the real canvas size* down a ladder of hardware encoders (NVENC → QSV → AMF → Media Foundation → VAAPI → VideoToolbox) and falls back to `libx264`; `FFMPEG_VCODEC` forces a codec, `FFMPEG_HWACCEL=auto` probes decode acceleration (software decode is the measured-faster default for the small eye frames). **`src/tools/gpuslot.py`** rations the limited NVENC sessions across parallel workers: the session limit is measured once per machine and cached; workers without a slot wait up to `NVENC_SLOT_TIMEOUT` then encode on CPU. `python src/tools/gpuslot.py` shows slot state; `--measure` re-measures after a driver update.

> The `-cx/-cy/-rows` flags exist but are currently ignored — crop 104/91 and 2 rows are hardcoded in the command builder.

### Step 4 — YOLOv11 Tracker

**Script:** `src/tracker/TrackerYolov11.py` — **requires `<ip>/stitched.mp4`** (step silently skipped otherwise) and `*RecordingMeta.xlsx` in ip.

```bash
python src/tracker/TrackerYolov11.py --input_folder <ip> --output_folder <op> --onnx_weight <weights.pt>
```

Runs the full detect → classify → trial-state-machine loop on the stitched video (details in [Tracker — How It Works](#tracker--how-it-works)). Every frame is processed at `DISPLAY_SIZE` **1176×712** — all pixel coordinates in CSVs, logs and the maze ROI live in this frame. Fixed inputs resolved from the repo root (the runner chdirs there): node map `src/tools/node_list_new.csv` and maze polygon `src/tools/maze_roi.txt` (restricts *rat* detections only; the run refuses to start on a resolution mismatch — redraw with `src/tools/define_maze_roi.py`). Sync CSVs are read from **op**, seconds files first (priority: `stitched_framewise_seconds.csv` → `<date>_Rat<N>_framewise_seconds.csv` → `stitched_framewise_ts.csv` → `<date>_Rat<N>_framewise_ts.csv`) — the unix-clock `_ts` files are a last resort only, so re-runs keep the `.txt` on session seconds.

**Outputs (op):**

| File | Contents |
|---|---|
| `<date>_Rat<N>.mp4` | Annotated video (boxes, trail, node markers, overlays) |
| `<date>_Rat<N>_Coordinates_Full.csv` | Per frame: `Frame_Index, Timestamp, Trial_Num, Rat_X/Y, Researcher_X/Y, JP_S_X/Y, JP_L_X/Y` |
| `<date>_Rat<N>.txt` | Per-trial node sequences, segment timing, velocities |
| `log_<date>_Rat<N>.log` | Run log (overwritten each run by design) |
| `RecordingMeta.xlsx` (copy) | Original + appended per-trial columns (see [RecordingMeta output columns](#recordingmeta-output-columns)) |
| `<date>_Rat<N>_framewise_seconds.csv` / `..._framewise_ts.csv` | Both sync CSVs, session-prefixed at the end of the run |

> Not headless: a live cv2 preview window opens; pressing `q` aborts the run.

**At the end of the worker** (after 5/8/d/n, so DLC keypoints and step 8's LFP are already there), step 4 also runs the former steps **f** and **w** for that op folder: [fix the .txt timestamps](#step-4-end--fix-txt-unix-timestamps-former-step-f) and [write/refresh the session NWB](#step-4-end--nwb-packaging-former-step-w). The keys `f` and `w` are retired; a saved preset or `HM_STEPS` string containing them still works (without `4` in the selection it refreshes the NWB of every op target).

#### Trial order check (part of step 4)

After tracking, `src/tracker/trial_order.py` compares the whole session with `RecordingMeta.xlsx`: every moment the rat was put down (not seen for ≥ 8 s, then seen ≥ 90 px away, with a researcher near, and staying there) is matched against all planned trials at once, by start node and by the goal where the rat was last before it was picked up. The result is printed and written to `<op>/trial_order_check.txt`:

- **as planned**;
- **another order** — the rows are not in the order in which the trials were run (e.g. a log that numbers the trials per goal). Without a correction, trials are missed or get another trial's goal and type;
- **wrong node** — the rat was put on a node that no other planned trial fits;
- **unsure** — anything else, also when the number of put-downs differs from the number of trials. Never corrected: check by hand.

| Setting (`hm_tracker_paths.txt`) | Default | Meaning |
|---|---|---|
| `TRIAL_ORDER_CHECK` | 1 | 0 = no check |
| `TRIAL_ORDER_FIX` | 0 | 1 = when the match is clear (another order, wrong node), the session is tracked again with the corrected plan, from the detections just made (no second detection run). `RecordingMeta.xlsx` in the **op** folder then lists the trials as they were run, with the columns `planned_row`, `planned_start_node` and `start_node_used_because`; the one in the ip folder is never changed. Not done when the metafile has Special_Trials or Unnormal_Intervals, which name trials by number |

On Rat6 20260720 and 20260721 all 50 put-downs are found and nothing else; with the rows of the metafile swapped or shuffled at random the order was right in 798 of 800 tries, and no wrong node was invented.

#### Tracking on the 12 separate cameras (`TRACK_MODE=cameras`)

Instead of the stitched picture, step 4 can look at the 12 eye videos themselves (`--mode cameras`, or `TRACK_MODE=cameras`; the default as soon as `RAT_OUTLINE_PATH` and `KEYPOINT_MODEL_PATH` are set and the session has the 12 videos). It needs step 2, but neither `stitched.mp4` nor step d.

| Part | What it does |
|---|---|
| `camera_clock.py` | Puts every camera on the ephys clock: its own time stamps (`.meta`), then the blue and red LED against the Trodes inputs, for each camera that sees them. The same frame number is 30 ms (start) to 87 ms (end) apart between cameras. Blue gives the exact time, red only tells which blink it is. The exposure runs over the picture in 24 ms; that is corrected per keypoint. Stops with a message when the cameras do not fit |
| `maze_geometry.py`, `src/tools/maze_calibration_2026.json` | Camera picture → maze in cm, with the height of the body part above the floor. Nodes are 36.3 cm apart. Each session is compared with reference pictures; a camera that hangs differently (> 6 px) stops the run |
| `camera_tracker.py` | Outline detector on the cameras, 13 keypoints (`keypoints.py`) in every view of the rat, corrected maze picture |
| `camera_fusion.py` | One rat out of all views. Each camera counts by the measured error of its keypoints (`src/dlc/measure_keypoint_certainty.py`), and hands over smoothly. **Position = neck**; **head direction** from snout, ears and midbrain, with its expected error. Where two cameras see the rat, the real height of every point is computed: a rat that stands up at the wall stays in its place, and the height of the neck is saved. A rat in the hand counts as put down once it is free for 1 s |
| `camera_mode.py` | Gives the tracker rat, researchers and nodes. **The trial rules are the same code in both modes** (`tests/test_trial_rules.py`) |

A clearly wrong start node or another order is corrected in this mode (`TRIAL_ORDER_FIX` is 1 unless set). The whole session is known before the first trial begins, so two rules are stricter here than on the stitched picture: when the put-downs clearly fit the plan, a trial starts only once the rat is put down for it (not when it walks past the next start node behind the researcher), and the ten minutes of a new-goal trial also end while no rat is seen (picked up just before). Everything seen in the videos is kept (`*_camera_views.npz`), so running step 4 again only repeats the trials (minutes); the videos are looked at again when they, the models or the clock of step 2 changed, or with `--again`. The run stops with a message when a video is shorter than its `.meta` file or a camera was moved. Another keypoint model (`KEYPOINT_MODEL_PATH`) is run on the kept cut-outs (`*_rat_views.mp4`).

More files in op: `*_Tracking_cm.csv` (all frames, real centimetres: neck, mid back, head direction, every keypoint with its certainty), `*_tracking_geometry.json` (scale and node positions, read by plots, NWB views and decoding), `*_Coordinates_Full_with_frames.csv` (as step d makes it). New columns in `*_Coordinates_Full.csv`: `Rat_Measured` (0 = `Rat_X/Y` is a node or the last place before), `MidBack_X/Y`, `Head_Direction_deg` (0 = right, 90 = up on the maze map, counter-clockwise), `Head_Error_deg`, `Rat_Certainty`, `Neck_Height_cm` (above the floor, only with two cameras; walking 4-8, standing up 12-25), `Neck_From` (1 seen, 2 from other points, 3 filled gap up to 0.3 s), `Cameras_Used`, `Cameras_Apart_cm`, `Rat_In_Hand`. The NWB gets `Head_Direction` (radians). Lengths and speeds in the `.txt` use the real distances; the stitched mode counts 0.30 m per corridor.

A new keypoint model: `src/dlc/export_keypoint_model.py` (in the DeepLabCut environment), then `measure_keypoint_certainty.py`.

### Step 5 — Trial Plotting

**Script:** `src/tracker/plot_trials.py`

```bash
python src/tracker/plot_trials.py --input_folder <ip> --output_folder <op> \
       [--no-seam-repair] [--max-speed 0.6] [--jump-ratio 3.0] [--max-spread 1.0]
```

- Prefers `*Coordinates_Full_with_frames.csv`, else `*Coordinates_Full.csv` + `stitched_framewise_seconds.csv` joined by `Frame_Index` — putting trial windows on the same stitched-seconds clock the decoder and NWB use. Falls back to parsing the `.log` (with a warning; no frame-index clock).
- Repairs one-frame "teleports" across camera-stitch seams (crossing a tile seam AND exceeding `--max-speed` AND `--jump-ratio`× local speed → interpolated).
- **Decoded-track overlay:** every `<op>/decoding/decoded_*.npz` from step b is loaded; per-trial decoded panels and actual-vs-decoded pages are added automatically.
- Output: `<op>/<YYYYMMDD>_Rat<N>_analysis_final.pdf` (session-anchored name — reruns overwrite in place). Pages: metadata summary, per-trial trajectory/speed, histograms, occupancy/speed maps, learning-index, graph-theory metrics, decoded-track pages.

### Step 6 — Video Compression

Master-level, **always last**, over every top-level `.mp4` in every `op*` folder. The encoder comes from `vcodec.select(mode='quality')`, probed at the **largest actual frame size found** (so an old GPU that can't encode the ~2352×1424 stitch fails at probe time, not mid-run); CPU fallback `libx264 -preset veryfast -crf 28`. Each video is re-encoded to `__temp_compressed.mp4` then atomically moved over the original; on failure the temp file is deleted and the original preserved. Force a codec with `FFMPEG_VCODEC=libx264`.

### Step 7 — Spike Sorting

**Script:** `src/sorter/sorting.py`

```bash
python src/sorter/sorting.py --input_folder <ip> --output_folder <op> --config <hm_tracker_paths.txt>
```

1. **Discovery** — `**/*.rec` under ip, read lazily via `trodes_rec.open_rec` (plus old `**/*.raw/*_group0.dat` exports whose `.rec` is gone). **Split-recording grouping:** files sharing (rat, date, phase) — phase from the recording name (`pre` / `maze|mazs|awake|hab` / `post`) — are one job: parts ordered by acquisition time and lazily concatenated, so a crash-restarted phase sorts as one continuous recording.
2. **Loading** — file-backed (memmap layout via `trodesBinaryLayout()`), never into RAM; fs 30 kHz, gain **0.195 µV/bit**.
3. **Probe** — 8×4 tetrode grid (32 tetrodes × 4 = 128 channels), 250 µm spacing, ±10 µm diamond contacts, `group` per tetrode.
4. **Preprocessing** — drop `EEG_TETRODES_<RAT>` channels → bandpass `FREQ_MIN`–`FREQ_MAX` (600–8000) → interpolate `BAD_CHANNELS_<RAT>` (50 µm) → optional `REF_CHANNEL_<RAT>` single-reference → global-median CAR → saved to `processed_binary/`. (The global-median CAR cancels any single reference exactly — the median shifts with a common offset — so `REF_CHANNEL_<RAT>` does not change the sorted data.) With `SHARED_NOISE_COMPONENTS=2` (default 0 = off), **shared-noise removal** (`src/sorter/shared_noise.py`) follows the median: a reference subtracts one waveform with gain 1 from every channel, so interference that reaches the tetrodes with different gains survives it (Rat6 20260722: a ~123 Hz pulse train, 0.4× on some tetrodes and 2.4× on others, which made 18 % of the sorted spikes artifact). Per 1 s block, up to that many patterns shared *between* tetrodes are fitted and removed, with a median-based time course so that spikes are left alone; a block without real interference comes back unchanged, and step 7 prints in how many blocks it acted. It changes `processed_binary/`, so keep the value a recording was sorted with. No manual whitening (the sorter whitens itself). With `ARTIFACT_BLANKING=1` (default 0), **artifact blanking** (`src/sorter/artifact_blanking.py`) runs on `processed_binary/` just before the sorter: moments where at least `ARTIFACT_MIN_TETRODES` (4) tetrodes cross `ARTIFACT_K_SD` (10) × noise SD within ±0.5 ms are set to zero on all channels (a spike lives on one tetrode), and moments where a channel exceeds `ARTIFACT_ABS_UV` (1000 µV) on that tetrode only, each ±3 ms. `processed_binary/` itself is not changed (Phy shows the real traces); the periods are saved in `processed_binary/artifact_periods.npz`. Made for the Jacky_tetrodes recordings (chewing / cable artifacts): on Rat1 20201005, 73–100 % of the spikes of the units MountainSort4 found on a tetrode fell inside these periods.
5. **Sorting** — MountainSort5 (default, scheme 2) or MountainSort4 per tetrode (`run_sorter_by_property('group')`), selectable via `SORTER`.
6. **Post-sorting**: duplicate-spike removal (0.3 ms censor) + redundant-unit removal → SortingAnalyzer (waveforms 1/2 ms, 3-PC, quality metrics) → automated **good/mua/noise** labels (noise gate: SNR > 2.5 & >100 spikes; mua gate: isolation distance > 8 & ISI violations — ratio ≤ 0.2 **or** ≤ 0.5 % of ISIs < 1.5 ms) → **Phy export** with `copy_binary=False` (`params.py` points at `processed_binary/` — the >100 GB recording is not duplicated) → writes `quality_check_labels.csv` and pre-fills `cluster_group.tsv` with these threshold labels → **Phy auto-curation** ([below](#phy-auto-curation-part-of-step-7)): the units are reclustered, cut and labelled the way they are curated by hand, so they arrive in Phy pre-curated (`PHY_AUTOCURATE=0` keeps the threshold labels).
7. **Cleanup** — everything deleted except `phy_export/` and `processed_binary/`.
8. **Clock QC with automatic repair** (master level, after sorting every op) — `src/nwb/clock_qc.py <op> --auto` checks the behaviour clock against the ephys clock from the data (running speed vs theta amplitude and spike rate; see *Analysis Conventions*). On **FAIL** it re-times the op folder's video-clock files in place — `*framewise_seconds.csv`, `*framewise_ts.csv`, the coordinates' `Timestamp`, the tracker `.txt` (Sync Seconds, durations, speeds) and `.log` (UTC times) — but only if the repaired clock passes the same check; every original is copied once to `<op>/clock_repair_backup/` and the repair is logged in `clock_repair_backup/clock_repair.json`. A repaired session's NWB is then refreshed (step-4 end), so positions and trials carry the corrected clock; spikes and LFP are not touched. Repaired sessions are listed at the end of the step: outputs of steps 5 / v / b / m made before the repair are on the old clock, so re-run those steps for them (later steps of the same run already use the fix). A failure no repair can verify changes nothing and is listed for review (re-run step 2). Reports: `<op>/clock_qc/clock_qc.json`. **Nothing is re-timed when step 2's LED fit proves the clock** (`<op>/sync_qc.json`: at least 90 % of the blinks paired, every stretch of the session within 50 ms): this check scatters by 0.1-0.3 s/h, so its alarm is false then.

Output: `<op>/<stem>_<sorter>_sorting_output/`. Curate with `phy template-gui phy_export/params.py`.

> - **Re-running step 7 does not sort recordings that already have a `phy_export/` again** (adding one new session to a folder sorts only that one), **but it auto-curates their Phy export again, replacing its curation with no backup** — also a hand curation or a checked one ([Phy auto-curation](#phy-auto-curation-part-of-step-7); `AUTO_CURATE_REDO=0` keeps them). To sort them again set `RESORT=1` in `hm_tracker_paths.txt` (or pass `--resort`): the old `phy_export/` is then moved to `<stem>_<sorter>_sorting_output.backup_<YYYYMMDD_HHMMSS>/` (the big `processed_binary/` is not copied — the new sort rebuilds it at the same path, so the backup's `params.py` still works). Delete the backup once you no longer need it.
> - **A sleep ip folder is emptied automatically.** An ip folder whose `.rec` files are all `pre` / `post` recordings is emptied (the folder itself stays) as soon as **all** of this holds: every recording has a complete `processed_binary/` in the op folder (written to the end: it has its `write_complete.json`, or the sort finished), and the session NWB holds `acquisition/lfp` and `emg_from_lfp` (`motion` is not required). Step 7 checks this right after it has written a `processed_binary/`, so before the long sorting; with steps 7 and 8 in one run the LFP is already there, because step 8 runs first. The runner checks once more at the end of a run with step 7 or 8. Otherwise the folder is kept and the reason is printed (e.g. after preset `18`, which does not sort, or step 7 alone without an NWB). A sort that is stopped after its ip folder was emptied is finished from `processed_binary/` by the next step 7 (with the filter settings it was written with). Maze folders are never touched. The ip folder is a copy, so **keep the original `.rec` on the recording drive**: `processed_binary/` is band-passed (`FREQ_MIN`–`FREQ_MAX`) and re-referenced, enough for Phy and step u, but not for a new LFP/EMG export or a sort with other filter settings. The op folder gets a `RAW_IP_CLEARED.txt` that says so. `processed_binary_tool.py --clean` (the GUI's *Delete processed_binary*) deletes `processed_binary/` of such a session like any other — finished sort, units in the NWB (or `--force`) — so the op folder is small enough to upload; rebuilding it later needs the `.rec` from the recording drive. `CLEAR_SLEEP_IP=0` in `hm_tracker_paths.txt` switches this off.
> - **`processed_binary/` is as big as the raw data (~27 GiB per recording hour).** Phy's trace view and step u need it, so do not delete it by hand. Once a session's curation is final and step u has written its units into the NWB, free the space with `python src/sorter/processed_binary_tool.py --clean --output_folder <op>` (dry run; add `--yes` to delete). It deletes only folders whose units are already in the NWB and saves a fingerprint first. To curate again later, rebuild it from the `.rec` with `--restore --input_folder <ip> --output_folder <op> --config <hm_tracker_paths.txt>`; the rebuild uses the same preprocessing code as step 7 and is checked against the fingerprint (it is byte-identical as long as the rat's channel settings and `FREQ_MIN`/`FREQ_MAX` are unchanged).
> - The sorter scripts exit 0 even on fatal errors so batches continue — check logs, not exit codes.

#### Tetrode (NT) channel mapping

`channel = (NT − 1) × 4 + (ch − 1)`, NT 1–32, ch 1–4 → channels 0–127 (NT1 = 0–3, NT2 = 4–7, … NT32 = 124–127).

### Phy auto-curation (part of step 7)

**Part of step 7** (it was step a): it runs at the end of a new sort's post-sorting, so a new sort arrives in Phy already curated, and, after the sorting, on the `phy_export` of every recording step 7 does not sort again (`RESORT=0`) — every `*_sorting_output/phy_export` in the op folder, even if its `.rec` is gone. **Script:** `src/sorter/phy_autocurate.py --output_folder <op|*_sorting_output|phy_export> [--n_jobs N]`, e.g. for a session tree, where step 7 does not run (no `ip*` folders).

Starting from the sorter's units (`spike_templates.npy`), each `phy_export` is curated the way it is done by hand in Phy — recluster a cluster, look at the pieces, keep the split or not, go on with the pieces:

1. **Recluster or keep each cluster** — every cluster with ≥ 300 spikes (first the sorter's units) is reclustered with the phy_genzel `recluster_n` (Gaussian mixture on the cluster's PC features — the exact computation of the Template GUI action, so `shift+alt+k` with the same n gives the same pieces in the same order) with n = 2, 3 and 4. The keep model gives each of the three splits P(keep), the probability that the curator would have kept it. The split with the highest P(keep) is kept if that is ≥ 0.30; otherwise the cluster stays whole. The keep model looks at the **action potentials** — the mean waveform of the cluster and of every piece in the recording — as you do in the waveform view: is each piece an action potential, and are two pieces one waveform at two amplitudes or two different waveforms ([below](#the-action-potential-rules-gold-et-al-2006)).
2. **Go on with the pieces** — every piece of a kept split is tried in the same way, up to 4 reclusters on top of each other.
3. **Label** every cluster that is left good / mua / noise (the label model). A split whose pieces all come out noise is undone (the cluster is noise whole). Nothing is merged.
4. **Interneurons** — a narrow waveform (CellExplorer trough-to-peak ≤ 0.425 ms) has its P(good) weighted ×1.5: fast-spiking interneurons are kept with more ISIs < 1.5 ms than a pyramidal cell may have (a 30 Hz interneuron with 1–3 % short ISIs is good; a 1 Hz pyramidal cell with 1 % is mua).
5. **Unsorted** — a good call with confidence < 0.4 is left `unsorted` for you to decide.
6. **Amplitude cut** — in every good cluster, spikes with |amplitude| > mean + 4 SD are split off as a separate noise cluster (amplitude artefacts).

**What the models learn from** — the hand curations and their `phy.log`. The phy_genzel Template GUI logs every action; the log is replayed into what the curator did: every recluster with its n and whether it was kept or undone (the undo key, or all its pieces merged together again; a recluster made in a session that was closed without saving says nothing and is left out), the merges and the labels. Because the recluster is reproduced exactly, the spikes of every cluster the curator looked at — also the pieces of the splits that were undone — are rebuilt from the log and checked against the saved `spike_clusters.npy`. Two random forests (300 trees each) are fit at run time on the tables this gives, in `src/sorter/phy_autocurate_data/`:

- **label model** (`training_clusters.tsv.gz`) — the final clusters of the curations listed in `training_datasets.tsv`, with the curator's label.
- **keep model** (`training_splits.tsv.gz`) — one row per `recluster_n` the curator made, kept or not kept, and the splits with n = 2, 3, 4 the curator did *not* make on the final clusters (not kept). Its features: the cluster that is cut, the mixture (likelihood and BIC gain over one component, how sure the assignment of the spikes is, the component weights), the pieces (minimum, maximum and spike-weighted mean of their features), every pair of pieces (the refractory cross-correlogram — one neuron cut in two leaves a gap at < 1.5 ms —, d′ and angle in PC space, amplitude ratio, how their rates change together over the recording), the action potentials of the cluster, of its pieces and of every pair of pieces ([the rules](#the-action-potential-rules-gold-et-al-2006)), and what the label model says of the cluster and of its pieces (in the table this comes from a label forest that did not see that recording).

The cluster features are computed here (no phy, no spikeinterface), all but the action potentials from the export alone: ISI violations (ratio / fraction), isolation distance and L-ratio (as SpikeInterface's), amplitude spread, drift and clipping, burstiness, presence and stability, acg_tau_rise (CellExplorer); **the waveform** — the unit's template (`templates.npy`) on its best channel: trough-to-peak, the half-widths of the trough and of the peak after it, the peaks before and after the trough, repolarization and recovery slopes, the number of peaks, baseline flatness, the energy before the spike, the amplitude profile over the tetrode's channels, and the shape itself (20 samples from −0.6 to +1.4 ms around the trough, trough = −1), with the SNR from the template's amplitude and the noise level the exported `snr` column implies; **a piece's waveform** in PC space (`pc_features.npy`) — its distance from the cluster it was cut from and from its nearest sibling (Mahalanobis / d′), its spread, and whether the difference is on one channel or on all; and the same for the sorter unit a piece comes from, the cluster it was cut from, its sibling pieces and the tetrode.

#### The action potential rules (Gold et al. 2006)

A piece of a unit shares its unit's template, so the template says nothing about what a cut does to the waveform. For the keep model the waveform of every cluster and every piece is therefore taken from the recording itself: `processed_binary/` (the `dat_path` of `params.py`) is read through **once, in order** — the snippet (1 ms before to 2 ms after the spike time, on the tetrode's channels) of up to 50 000 spikes per sorter unit goes into the scratch folder (0.7 kB a spike), and a cluster's action potential is the mean of up to 500 of its snippets. It is measured against what an extracellular action potential looks like according to Gold, Henze, Koch & Buzsáki, *On the origin of the extracellular action potential waveform: a modeling study*, J Neurophysiol 95:3113–3128 (2006) — CA1 pyramidal cells recorded intra- and extracellularly at once, and their compartmental models:

| Rule (from the paper) | Measured on the mean waveform (channel with the deepest trough) | Counts as a violation |
|---|---|---|
| Three phases: a brief positive **capacitive** peak, a much larger negative **Na⁺** peak, a longer, slowly decaying positive **K⁺** phase. The capacitive peak is ≤ 5 % of the Na⁺ peak in 73 % and ≤ 10 % in 95 % of 307 EAPs (mean 6 %); it grows only along the apical trunk | `ap_cap_ratio`: positive peak in the 0.5 ms before the trough / trough | from 0.30 (full at 0.80) — band-passed data, see below; wide-band it would be 0.10 |
| The Na⁺ phase is 0.35 ms (narrow) to 0.95 ms (the widest kind, 9 % of EAPs) wide at 25 % of its peak; it widens a little with distance from the soma (r = −0.25 with amplitude) | `ap_na_w25` (ms) | below 0.15 (full at 0.08) or above 1.00 ms (full at 1.50) |
| The negative peak is the largest deflection; the K⁺ phase begins and ends fast or slowly depending on the cell's K⁺ channels and can be negligible | `ap_pos_ratio`: largest positive deflection / trough; `ap_k_ratio`, `ap_k_t`, `ap_k_w25`, `ap_k_na_dur`: the K⁺ peak, its time, its width at 25 %, its width / the Na⁺ width | positive deflection from 0.70 of the trough (full at 1.20) |
| One negative peak: a "W" (two) arises far from the soma at ≈ 10 µV, and only rarely at a detectable amplitude (1 recording of 38) | `ap_n_neg`: negative peaks ≥ 20 % of the trough within 1 ms of it | 2 or more |
| Where a spike is large enough to be detected, the position of the electrode changes its amplitude and hardly its shape | `ap_ch_rank1`: share of the waveform's energy over the tetrode's channels that is one shape, scaled per channel; `ap_ch_lag`: time between the troughs of the channels with ≥ half the depth | rank-1 share below 0.90 (full at 0.60); troughs > 0.10 ms apart (full at 0.30) |
| Flat before the spike (the average carries a few µV of LFP at most) | `ap_base`: RMS 1.0–0.6 ms before the trough / trough | from 0.15 (full at 0.40) |

`ap_viol` is the sum of the violations (0 = follows every rule). For a split the keep model gets these numbers for the cluster that is cut and the minimum, maximum and spike-weighted mean over its pieces, plus `ap_viol_gain` (does the cut leave a piece that is more of an action potential than the cluster was). And, because **a neuron's waveform is set by its ion channel densities and stays the same for hours while its amplitude changes**, for every pair of pieces: `wf_sin` (sine of the angle between the two mean waveforms over all channels — 0 when one is the other scaled, as for one neuron at two amplitudes), `wf_shape_sin` (the same for the shape alone, each on its own largest channel), `wf_prof_cos` (their amplitude profiles over the channels), `wf_amp_ratio`, and the differences in the Na⁺ width, the K⁺ peak (size and time) and the capacitive peak — what differs between two neurons. These are inputs to the keep forest, which learns from the hand curations how much each one counts; no split is kept or refused by a rule alone. The label model does not use them (it still sees the unit's template).

**The paper's numbers are of wide-band recordings (1 Hz – 3/5 kHz); the sorted recording is band-passed** (300 or 600 Hz – 6 or 8 kHz, zero-phase), which puts a positive lobe on either side of the trough and narrows it. On the 83 clusters labelled good by hand in Rat6 20260720 pre the capacitive peak is 0.19 of the trough in the median (95 % below 0.56) instead of ≤ 0.10, the Na⁺ width 0.18–0.43 ms (median 0.34) instead of 0.35–0.95 ms, and the baseline 0.10 (95 % below 0.15). The limits of those three rules are therefore set where the hand-curated good clusters are, not at the paper's values (`AP_RULE_*` in the script); the other rules needed no change (one negative peak in 99 % of the good clusters, rank-1 share ≥ 0.96 in 95 %, troughs within 0.07 ms). The measurements themselves go into the model unchanged, so only `ap_viol` depends on these limits.

Without the recording (an export whose `processed_binary/` is gone) there are no action potentials: a second keep forest, fit on the same reclusters without these columns, decides instead — what `AUTO_USE_AP=0` also does.

**Written into `phy_export/`** (as Phy itself would save them): `spike_clusters.npy` (a unit kept whole keeps the sorter's id; pieces get new ids in the order Phy would create them: the pieces left by the first reclusters in unit order, then those of the second ones, …, then the amplitude cuts), `cluster_group.tsv`, the `cluster_<metric>.tsv` columns (a piece inherits its unit's values, as on a split in Phy — step u recomputes them), two review columns `auto_conf` (confidence of the label) and `auto_step` (`asis` = a unit kept whole, `L1-n4` = a piece of the unit's `recluster_n` 4, `L2-n2` = a piece of a piece, cut with n = 2, `asis(split4-reverted)` = a split undone because all its pieces were noise, `…+amp4SD`), and `_auto_curation/` with `cutting_log.txt` (for each unit: P(good / mua / noise) of the whole unit, P(keep) of its n = 2 / 3 / 4 splits, the splits that were kept, every cluster with its label and confidence), `cutting_log.tsv` (one row per cluster, with its `path`: `n4k2/n2k0` = piece 2 of the unit's `recluster_n` 4, then piece 0 of that piece's `recluster_n` 2 — enough to rebuild the cluster's spikes), `units.tsv`, `amplitude_cuts.tsv`, `review_list.tsv` (unsorted and low-confidence clusters), `same_neuron_candidates.tsv` (good clusters cut from one unit that share a refractory period — cross-ISIs < 1.5 ms far below chance — so probably one neuron: merge them in Phy if the waveforms agree; nothing is merged for you) and `original/` (the step-7 metric files). Phy's cache in `.phy/` is cleared (the GUI layout is kept).

**Checking it in Phy** — sort the cluster view by `auto_conf` to see the least certain calls first, or work through `review_list.tsv`; then run step u as before. Step u reads `cluster_group.tsv` as your curation, so check before step u.

**Always redoes, without a backup.** An export that was curated — by hand (splits/merges in `spike_clusters.npy`, labels that differ from the threshold labels, or label/split actions in `phy.log`) or automatically (`_auto_curation/curation.json`, including a version you have since checked in Phy) — is curated again from the sorter's units and its curation is replaced; nothing is backed up. So re-running step 7 on a folder replaces the Phy curation of every sorted recording in it; set `AUTO_CURATE_REDO=0` to keep them (a new sort is still curated). The export (templates, PC features, amplitudes, spike times and the `snr` column) is enough for everything but the action potentials, for which the recording in `processed_binary/` is read through once (at the speed of the disk: a few minutes for a 50 GB recording on a local drive, about 9 min from the share) into a scratch folder that is deleted afterwards (0.7 kB per spike, at most 50 000 spikes per unit — about 5 GB for 200 units). It also runs on exports whose `processed_binary/` is gone: the keep model then decides without the action potentials, and `cutting_log.txt` says so. The curation itself takes 2–5 min per recording with 6–10 jobs (three mixtures per cluster instead of one per unit).

| Setting (`hm_tracker_paths.txt`) | Default | Meaning |
|---|---|---|
| `PHY_AUTOCURATE` | 1 | 0 = no auto-curation in step 7: a new sort keeps the threshold labels, sorted ones are left as they are |
| `AUTO_CURATE_REDO` | 1 | 0 = step 7 leaves curated exports of recordings it does not sort again alone, instead of curating them again |
| `AUTO_GOOD_MIN_CONF` | 0.4 | good calls below this confidence → unsorted (0 = never unsorted) |
| `AUTO_GOOD_BOOST_NARROW` | 1.5 | weight on P(good) of narrow-waveform clusters (1 = same rule as pyramidal) |
| `AUTO_SPLIT_BIAS` | 1 | > 1 reclusters more readily, < 1 less: a split is kept if P(keep) ≥ 0.30 / this |
| `AUTO_AMP_CUT_SD` | 4 | amplitude cut at mean + this × SD (0 = no cut) |
| `AUTO_USE_AP` | 1 | 0 = the keep model decides without the action potentials (as for an export whose recording is gone) |
| `AUTO_CURATE_JOBS` | auto | parallel worker processes (`auto` = [fitted to this computer](#worker-processes-n_jobs); a number wins over `N_JOBS`) |

**How well it agrees with manual curation** — leave-one-recording-out over the hand curations it is trained on (`evaluate`, below: the models are fit on the other recordings, the held-out recording is curated from its sorter units and compared with its hand curation). Good-cluster F1 = matching good clusters (Jaccard ≥ 0.5) on both sides; spike accuracy = same good/mua/noise label:

| Held-out recording (curated from scratch) | Good F1 | Good recall | Good precision | Spike accuracy | v1 retrained on the same curations: good F1 | v1 as it was (4 other recordings): good F1 |
|---|---|---|---|---|---|---|
| Rat6 20260720 pre | **0.72** | 0.67 | 0.77 | 0.84 | 0.62 | 0.58 |
| Rat6 20260720 post | **0.71** | 0.68 | 0.74 | 0.84 | 0.67 | 0.59 |
| Rat6 20260722 pre | **0.77** | 0.79 | 0.75 | 0.88 | 0.71 | 0.63 |
| Rat6 20260722 post | **0.80** | 0.80 | 0.80 | 0.91 | 0.72 | 0.63 |
| Rat6 20260731 pre | **0.87** | 0.86 | 0.88 | 0.96 | 0.81 | 0.73 |
| Rat6 20260731 post | **0.78** | 0.74 | 0.83 | 0.90 | 0.70 | 0.68 |
| Rat5 20260721 pre | **0.86** | 0.80 | 0.93 | 0.88 | – | – |
| Rat5 20260721 post | **0.80** | 0.76 | 0.85 | 0.91 | – | – |
| **mean of the 6 Rat6** | **0.77** | 0.76 | 0.79 | 0.89 | 0.71 | 0.64 |
| **mean of the 8** | **0.79** | 0.76 | 0.82 | 0.89 | – | – |

These are the numbers of v2.1 trained on the 13 curations that are in the tables (below), each of the eight held out in turn. All eight are hand curations made from scratch in Phy (15 Oct – 11 Nov 2026); the five other curations in the tables are in every training set and never held out. v1 (unit decision split2 / split4 from the whole unit's features, targets derived from the final curation by spike overlap) reached 0.64 on the six Rat6 recordings with the four recordings it had, and 0.71 when retrained on those six curations; v2 reaches 0.77 on them. Where v1 went wrong on these recordings was the cuts, not the labels: 21 % of the curator's good clusters stayed inside a cluster it did not cut, and 28 % of its own good clusters were pieces it had cut where the curator had not; a wrong label on a correctly cut cluster was 5–10 %. With v2 a good cluster cut where the curator did not cut is rare (about 2 per recording, against 18), and what is still missed is mostly a cut that was not made (about 15 good clusters per recording, of 102) and good clusters labelled noise or mua (about 8).

**The action potentials do not change this number.** On the eight from-scratch curations alone the keep model reaches good F1 0.790 with the action-potential columns and 0.790 without them (recall 0.766 / 0.762, precision 0.818 / 0.822); on the six Rat6 curations 0.766 against 0.768. Single recordings move by up to 0.015 either way. The columns are in the model, and they are what the curator looks at, but what they say about a cut is evidently already in the isolation, ISI and amplitude features; `AUTO_USE_AP=0` gives the same agreement without reading the recording.

What the logs of the six Rat6 curations say about the procedure itself: a `recluster_n` is tried on about 190 clusters per recording, first with n = 2 (39 %), 4 (42 %), 3 (17 %) or 5 (2 %), and 57 % of the clusters that are tried are left whole again (undo, or all pieces merged back); a split is kept when it divides the cluster into substantial parts that each gain isolation and lose ISI violations, and undone when it only peels a small outlying group off. A quarter of the units end up cut; every final cluster has a label set by hand.

Settings found by the same leave-one-out on the six Rat6 curations (v2.0): keep threshold 0.25–0.30 is a flat optimum (0.77; 0.75 at 0.4–0.5, 0.71 at 0.15); leaving n = 3 out, at most 2 levels instead of 4, no amplitude cut, or not undoing all-noise splits changes nothing measurable (0.76–0.77), nor does taking the label model's opinion out of the keep model (0.76). **Which curations to train on matters more:** adding the 28 task sessions curated with `recluster_n` between 29 Jul and 6 Sep 2026 lowers the agreement with these six to 0.72–0.74 (spike accuracy 0.83–0.87) — they were labelled with an older, more permissive convention (many more mua and good clusters, more splits kept), which the models then reproduce. The other way round, the models agree less with those older task curations (good F1 0.65 on six September sessions, against 0.70 for models trained on September sessions), for the same reason. Keeping only a sample of the candidate splits the curator never made shifts P(keep) upwards and needs another threshold, so all of them are in the table.

**What is in the tables now (11 Nov 2026): 13 curations made or checked between 15 Oct and 11 Nov 2026** — 4742 final clusters, 1949 reclusters by the curator (751 kept) and 11 412 candidate reclusters never made (`training_datasets.tsv` lists them):

| Curations | How they were made | Good F1 on the 8 held-out recordings when they are added |
|---|---|---|
| Rat6 20260720, 22, 31 pre + post; Rat5 20260721 pre + post (8) | by hand, from the sorter's units | 0.790 (these eight alone) |
| Rat6 20260727 post (1) | by hand, from the sorter's units; its recording is gone, so its rows have no action potentials | 0.789 |
| Rat5 maze 20260721, 23, 24, 27 (4; `maze/op2`, `op4`, `op5`, `op6`) | automatic curation v2.0, checked and saved in Phy on 11 Nov 2026; every one replays exactly into its saved curation | 0.789 |
| **not in the tables:** Rat5 maze 20260720 (`maze/finished/op1`), Rat6 20260727 pre, Rat5 20260720 pre + post (4) | started from an automatic curation of v1 or older | 0.782 |
| **not in the tables:** Rat5 maze 20260722 (`maze/temp/op3`) | automatic curation v2.0, opened in Phy but not saved since: still the model's own output | – |

The differences between the first three rows are within what single recordings scatter (up to 0.03 either way), so more curations of the same convention neither help nor hurt yet; they are in the tables because they add the second rat and the maze sessions. The four that started from an older automatic curation are left out: the cuts that curation made are not in `phy.log` and cannot be rebuilt, so 28–44 % of their final clusters have no history (163 of 584 in `op1`), and the reclusters that the log does give are almost only the ones the curator tried on top and undid (333 of 343 not kept in `op1`, against 55–75 % in a curation from scratch) — a one-sided sample that makes the keep model cut less (good recall 0.753 against 0.764). The 40 task and habituation sessions curated between July and September 2026 are left out for the reason above.

**Adding a curation (re-training)** — a curation can be learned from if it was made by hand in Phy (the phy_genzel fork) from the sorter's units and its `phy.log` is still in the `phy_export`: the log is what tells which splits were tried and which were kept.

**An automatic curation that you checked in Phy can be learned from too** (v2.0 or later, whose `_auto_curation/cutting_log.tsv` names every cluster by its path). Its cuts are rebuilt from that file (the recluster is exact, so they are verified spike for spike against the saved `spike_clusters.npy`) and put in front of your log: a recluster it made and you left standing counts as **kept**, one whose pieces you merged together again as **not kept**, the labels you changed are the labels (and marked as set by hand), the ones you left are taken as approved, and what you cut or reclustered yourself is learned as in a hand curation; its amplitude cuts are part of the history but not something the keep model learns. This only holds for a folder you have **finished checking and saved** — training on an unchecked automatic curation teaches the models their own output (`train` warns when nothing was changed by hand). It is used only if the log, replayed from the automatic curation, ends exactly in the saved curation; a log with sessions from before the automatic curation, or an automatic curation of v1, is replayed from the sorter's units as before, which explains only the clusters that were never cut automatically.

Add it to the training tables (an existing dataset of the same name is replaced; rows of the others are kept):

```bash
python src/sorter/phy_autocurate.py train --curated <phy_export> --names Rat7_20261201_op2 --cache <scratch folder>
python src/sorter/phy_autocurate.py evaluate --curated <phy_export_1> <phy_export_2> <phy_export_3> \
       --names A B C --cache <scratch folder>     # leave-one-recording-out agreement
       # [--train_only <phy_export_4> --train_only_names D]: in every training set, never held out
       # (checked automatic curations: the model's own cuts cannot be the yardstick)
```

`train` only reads the `phy_export` and its recording (`processed_binary/`, for the action potentials: one pass in order, about 9 min for a 2-hour 124-channel recording on the share at 100 MB/s; a curation whose recording is gone can still be added, its rows then have no action potentials). It replays the log and computes, once, the features of every cluster the curator saw and of the candidate splits, into `--cache/<name>/` (a few MB of tables: `clusters.tsv`, `splits.tsv`, `pairs.tsv`, `actions.tsv` — what became of each logged action —, `replay.json`; a folder that is already there is reused, one made before v2.1 is computed again), and says how much of the curation the log explains. `evaluate` also keeps the snippets it read in `--cache/<name>/waveforms/` (about 5 GB per recording) so that the recording is read once and not twice; delete them when you are done. Final clusters whose history the log does not give — cut or merged outside the logged actions, or a log that starts after the curation began (a curation that started from an automatic one) — are stored but not used for training. `evaluate` uses the same folders. Commit the three `phy_autocurate_data/` files (`training_clusters.tsv.gz`, `training_splits.tsv.gz`, `training_datasets.tsv`).

### Recompute Metrics after Phy curation (part 1 of step u, formerly step r)

**Runs as:** the first part of [step u](#step-u--add-curated-units-to-nwb), for every phy folder of the session — also when the session has no NWB yet (then only the metrics are written), so step u is also how you prepare a session for labelling in Phy. Standalone, without touching the NWB (faster: no per-spike waveforms): `src/sorter/recompute_metrics.py --output_folder <op|sorting_output|phy_export> [--n_jobs N]`.

Recomputes all quality + template metrics on the **curated** sorting (loaded directly from `spike_times.npy` + `spike_clusters.npy` so manual splits/merges are honoured) and writes into `phy_export/`: `curated_quality_metrics.csv`, `curated_template_metrics.csv`, per-metric `cluster_<metric>.tsv` (visible as Phy columns), **`curated_templates.npy`** (+ unit/channel id files — Phy's own `templates.npy` is stale after merges).

**Step u changes no label.** `cluster_group.tsv` — your manual good/mua/noise labels — is never touched; step u reads it as the human truth (`quality_label`) and falls back to the automated label only for units you did not label. The automated labels (`quality_check_labels.csv` → NWB `auto_quality_label`, and `cluster_auto_group.tsv`, the `auto_group` column in Phy) also stay as step 7 wrote them, so a unit you made by a merge or split in Phy has no automated label (`unsorted`). Only the standalone `recompute_metrics.py` still rewrites the automated labels, as step r did.

Before computing, **duplicated spikes** are dropped from each unit: a spike ≤ 0.3 ms after the previous spike of the same unit (typically from merging two clusters that both caught it), keeping the first — the same rule the sorting pipeline uses. Step u drops exactly the same spikes from the NWB `spike_times`, so metrics and NWB describe the same spike trains. Phy's own files are not changed, so Phy's ISI view still shows those spikes in its first bin. **Redundant units** (two units where > 80 % of one's spikes coincide within 0.4 ms with the other's, after aligning template peaks) are only **reported**, never removed: `redundant_units.csv` (one row per pair, with `suggested_drop` = the unit the sorting pipeline's `minimum_shift` rule would drop) and a `redundant_with` column in Phy (`cluster_redundant_with.tsv`). Merge or delete them in Phy, then re-run step u.

> **ISI violations ratio ≠ Phy's ISI histogram.** `isi_violations_ratio` (SpikeInterface, Hill et al. 2011) = `n_violations × T / (2 × N² × 1.5 ms)` over the whole `recording.dat`, so it scales with 1/rate²: a 0.3 Hz place cell with 3 violations scores ~6, a 25 Hz interneuron with 300 scores ~0.1. Phy's ISI view uses 1.02 ms bins (its second bin, 1.02–2.04 ms, straddles the 1.5 ms threshold) normalised over ISIs < 50 ms. Also, after a merge/split Phy copies the parent's metric values to the new cluster until step u runs again.
>
> **The mua gate therefore also accepts `isi_violations_fraction`.** Step u writes `isi_violations_fraction` = `isi_violations_count / (num_spikes − 1)`, the fraction of ISIs < 1.5 ms, which does not depend on the firing rate (it is in `curated_quality_metrics.csv`, `cluster_isi_violations_fraction.tsv` and so in the NWB units). A unit passes the ISI part of the mua gate when the ratio is ≤ 0.2 **or** the fraction is ≤ 0.005 (`ISI_GATE` in `sorter_common.py`). Example: a 0.4 Hz CA1 pyramidal cell over 70 min (~1670 spikes) with 4 violations has ratio 2.0 (each violation adds 0.5, so ratio ≤ 0.2 alone means zero violations) but fraction 0.0024, so it stays good. The phy_genzel fork shows the same fraction as a live column.

### Step 8 — LFP + Motion + EMG-from-LFP

Three scripts run in order per worker, all writing into `<op>/LFP_Output/` with a `<Rat>_<YYYYMMDD_HHMMSS>_` session prefix:

```bash
python src/sorter/export_lfp.py          --input_folder <ip> --output_folder <op> --output_rate 1500
python src/sorter/export_emg_from_lfp.py --input_folder <ip> --output_folder <op>
python src/sorter/export_motion.py       --input_folder <ip> --output_folder <op>
```

**`export_lfp.py`** — builds the LFP for **every channel (128)** from the 30 kHz wideband in `<recording>.rec` (`trodes_rec.open_rec`; an old `<recording>.raw/*_group0.dat` is used if there is no `.rec`): × **0.195 µV/bit**, zero-phase 4th-order Butterworth low-pass **700 Hz**, every 20th sample → **1500 Hz** (`src/sorter/lfp_from_raw.py`; column `k` = hardware channel `k` = nTrode `k//4+1`, channel `k%4+1`). Without a `.rec` or raw export it falls back to an old `exportLFP` export, `<recording>.LFP/*.dat` (from the retired step e), which has only **one channel per nTrode** (voltage × header `voltagescaling`; `--output_rate 1500` overrides the sometimes-lying header fs). `--source raw|export|auto` forces either. Multiple recordings = sessions concatenated chronologically.

The per-sample data goes into the session NWB as `acquisition/lfp` (float32 µV, gzip, chunks of 50 s × 1 tetrode); `processing/sleep/session_info` holds the `channel_map` (column → nTrode/channel) and `lfp_reference` (`none` = read from the `.rec` without Trodes' `rawRef`; `trodes_raw_export` / `trodes_exportlfp` = a fallback source with Trodes' reference already in it). Re-running on a session whose NWB holds an LFP with a different channel count or a different `lfp_reference` (NWBs from before this was recorded count as different) replaces it, plus `session_info`, `theta_delta_ratio` and `acquisition/emg_from_lfp`, which step 8's EMG step then writes again. Likewise a stored `theta_delta_ratio` made from another channel or other bands than `session_info.theta_delta` now records (all NWBs from before the pyr-tetrode / 6–12 Hz change) is replaced, with its `session_info`. The old LFP's space stays in the file until `python src/nwb/compact_nwb.py <op>`. Re-running on an NWB from before the single-channel EMG was dropped also removes its `awakeness` / `emg_rms` and `session_info.emg_channel_index`. The `.npy` below are written only with `--keep-npy` / `KEEP_NPY=1`:

| File (`{pfx}` = session prefix) | Contents |
|---|---|
| `{pfx}lfp_data.npy` | (n_samples × n_channels) float32 µV |
| `{pfx}lfp_timestamps.npy` | synthetic gapless seconds = `arange(n)/fs` |
| `{pfx}session_boundaries.npy` | `{name, start, n}` per concatenated session |
| `{pfx}channel_map.npy` | `{index, ntrode, channel, source_file}` per column |
| `channels_npy/{pfx}lfp_nt<NN>_ch<CC>.npy` | one file per channel (fast single-channel reads) |
| `{pfx}sleep_channels.npy` | `{cortex, sr, pyr}` tetrodes from `SLEEP_CHANNELS_<RAT>` |
| `{pfx}cleanest_channel_indices.npy` / `{pfx}channel_snr_scores.npy` | top-3 sleep-band-SNR channels |
| `{pfx}theta_delta_ratio.npy` | per-sample θ (6–12 Hz) / δ (1–4 Hz) power of the `pyr` tetrode from `SLEEP_CHANNELS_<RAT>` (its lowest channel not in `BAD_CHANNELS_<RAT>`; the cleanest channel when there is none), 1 s epochs |

**`export_emg_from_lfp.py`** — Buzsáki EMG-from-LFP (300–600 Hz band-pass, sliding ±0.2 s mean pairwise cross-channel correlation) on one channel per tetrode, leaving out the rat's `BAD_CHANNELS_<RAT>` and `EEG_TETRODES_<RAT>` (a tetrode whose first channel is bad uses its next one; `--include_bad` keeps them, `--exclude_bad` also drops low-SNR channels): `{pfx}emg_from_lfp_5hz.npy` (+timestamps), `{pfx}emg_from_lfp.npy` upsampled onto the LFP time axis. Falls back to the 30 kHz `.rec` (or an old raw `.dat`) if the LFP export is missing or too low-rate.

**`export_motion.py`** — headstage IMU `AccelX/Y/Z` from `.analog` folders, resampled to 1500 Hz: `{pfx}motion.npy`, `{pfx}motion_timestamps.npy`, `{pfx}motion_accel.npy` (movement envelope, TheStateEditor port), `{pfx}motion_session_boundaries.npy`.

> - **Timestamps are synthetic** (sample/fs, gapless): real inter-recording gaps are not represented — use `session_boundaries.npy`.
> - The only EMG is `emg_from_lfp*` (cross-channel correlation across all channels). The old single-channel `emg_data`/`emg_rms` and `awakeness` are no longer written.
> - Running `export_lfp.py` by hand **must** include `--output_rate 1500` or downstream timestamps can be ~20× off.

### Step l — Rewrite the NWB LFP from the old LFP_Output export

```bash
python src/nwb/rewrite_nwb_lfp.py --output_folder <op> [--rate 1500] [--dry-run]
```

For sessions whose NWB got its LFP from an `LFP_Output/*lfp_data.npy` export before step 8 wrote the NWB itself. Two faults are repaired there: `create_nwb` paired that LFP with the 5 Hz `*_emg_from_lfp_timestamps.npy` and cut it to their length (a ~20 000-sample stub stamped at 5 Hz), and some exports stamped a 1 kHz LFP at the 30 kHz acquisition rate (the trace "lasts" 1/30 of the session) — in the NWB and in `lfp_timestamps.npy` alike. The export's samples are right in both cases.

Per session, on a **local copy** (the share is slow, and an interrupted write must not leave a broken NWB there):
1. the export's true rate — its stamped rate when the export ends with the spikes, else the standard rate that does (or, for an export that runs on after the spikes, the rate at which the LFP's high-frequency power follows the population spike rate); with spikes, that covariation always cross-checks the rate;
2. the old `acquisition/lfp` (with `session_info` / `theta_delta_ratio`; EMG, motion and scorings stay) is dropped, its space given back with `h5repack` when installed (else `compact_nwb.py` later), and the export is written in step 8's layout — float32 on a rate, gzip chunks, `processing/sleep/session_info` with the `channel_map` and `lfp_reference = trodes_exportlfp` — at `LFP_OUTPUT_RATE` (1500 Hz; a 1000 Hz export is resampled 3/2 with `resample_poly`, recorded in `session_info.rewritten`);
3. verified: every other object bit-identical, the LFP equal to what was meant to be written, `theta_events` accepts it with its channel map;
4. only then swapped in: the original NWB → `<op>/lfp_fix_backup/<name>.nwb.prelfpfix`, record in `lfp_fix_backup/lfp_fix.json`; a 30 kHz-stamped `lfp_timestamps.npy` is restamped (`arange(n)/fs`, original in `LFP_Output/lfp_fix_backup/`).

Re-running is safe: an NWB already rewritten at that rate, or holding step 8's own LFP, or a session without `LFP_Output`, is left alone (`--force` overrides). Exit code 1 = stopped, nothing in the op folder changed. `LFP_FIX_DRY_RUN=1` in `hm_tracker_paths.txt` (or `--dry-run`) does and verifies everything on the local copy and changes nothing — a safe first pass over a whole tree. Re-run step `v` afterwards: its theta pages read this LFP.

### Step d — DeepLabCut Export + Inference

**Scripts:** `src/dlc/tracking_eyes.py` → `src/dlc/dlc_coordinates.py`

Part 1 maps every tracked frame to the eye camera that captured it (1176×712 gridded into 6×2 regions of 196×356 px; bottom-row frames flipped 180°), cuts a square box around the tracked rat out of that eye frame, and writes the boxes as videos + `<csv>_with_frames.csv` (adds `region_id`, `extracted_frame_idx`, `crop_x0`, `crop_y0`, `crop_scale`). The whole eye frame is **no longer saved** (the former `collected_frames.mp4`). Opens a live preview by default (`--no-vis` disables; `q` aborts).

The box: `DLC_CROP_CM` / `--crop_cm`, default 40 cm ≈ 106 px. `Rat_X/Rat_Y` are mapped back from the stitched canvas into the eye frame (undoing the `join_views.py` crop of 104 / 91 px), at ≈ 2.6 eye px per cm (2352 px canvas = 9 m maze). Near a frame border the box is shifted back inside the frame, never padded. The box corner is stored per row as `crop_x0`, `crop_y0` (eye-frame px, after the 180° flip for the bottom row).

Two videos come out, with the **same frames, order and size** (`DLC_CROP_SCALE` / `--crop_scale`, default 1 → 106×106 px, the camera's own scale; 4 → 424×424 px), both encoded by ffmpeg as H.264 at CRF 12 (OpenCV's `mp4v` only when ffmpeg has no libx264) and both skipped by step 6's compression:

| File | How the box is saved (when `crop_scale` > 1, enlarged) | Use |
|---|---|---|
| `collected_frames_crop.mp4` | as cut (scale 1) or Lanczos enlargement — **real camera pixels only** | measurements, DeepLabCut (default) |
| `collected_frames_crop_sr.mp4` | Real-ESRGAN super-resolution (`realesr-general-x4v3`, `src/dlc/super_resolution.py`; always 4×, then resized to the saved size, so at scale 1 it is shrunk back to 106 px) | looking at the rat; sharper, but the extra detail is **drawn by the network**, not recorded (the camera has ≈ 2.6 px per cm) |

The super-resolved video needs PyTorch (GPU when available, else CPU — slow) and the 5 MB model file, downloaded once into `<repo>/models/` or taken from `DLC_SR_MODEL`. `DLC_CROP_SR=0` / `--no-sr` skips it; when PyTorch or the model is missing it is skipped with a message and the plain video is still written. A point in either video maps back with `eye x = crop x / crop_scale + crop_x0` (`crop_pixel_to_eye_pixel` in `tracking_eyes.py`).

Part 2 runs **only if `DLC_CONFIG_PATH` points to an existing DLC `config.yaml`** (shuffle from `DLC_SHUFFLE`, default 2): `deeplabcut.analyze_videos` on `collected_frames_crop.mp4` (`DLC_VIDEO=sr` → the super-resolved one; the DLC model must have been trained on that kind of video, not on whole eye frames), converts the keypoints from crop pixels back to eye-frame pixels, merges per-bodypart `_x/_y` back into the CSV rows, **re-centres all keypoints on `mid_brain`** (that bodypart must exist), overwrites the CSV in place, and writes a DLC-labelled QC video.

### Step 9 — Cleanup

Inline in `runner.py` (`clean_folder`): deletes top-level directories in each **ip** folder matching `*.DIO`, `*.raw`, `*timestampoffset*`. The `.rec` files are never touched. Irreversible; errors silently ignored — run only after steps 2/7 are verified.

### Step 4 (end) — Fix .txt Unix Timestamps (former step f)

**Script:** `src/tracker/fix_txt_timestamps.py --output_folder <op> [--dry_run]`

Remediation for sessions re-tracked before the sync-CSV rename fix: their `<date>_Rat<N>.txt` carries unix timestamps (~1.7e9 s) instead of session seconds. The two sync CSVs are frame-aligned, so unix → seconds is an exact per-frame mapping: the step builds it from `*framewise_ts.csv` ↔ `*framewise_seconds.csv` and rewrites the `.txt` in place (original kept once as `<name>.txt.unixbak`). Only numeric values > 1e6 in the two timestamp positions (`Trial End (Sync Seconds):` and each transition's `(t_start, t_end)`) are converted — healthy files are left byte-identical, so the step is idempotent; `N/A` and durations are untouched. A CSV pair is only used if `unix − seconds` is one constant offset (the sync step writes them that way); a pair from two different sync runs is refused and the `.txt` left untouched. Same-prefix pairs are tried first. It runs right before the NWB is written, so `Trials_Data` always gets the corrected values.

### Step n — Node Analysis

**Script:** `src/node_analysis/hex_maze_analysis.py --input_folder <ip> --output_folder <op>`

Processes every `.xlsx` in ip (sheet `raw`, else the first sheet) and writes a formatting-preserving copy `<name>_results.xlsx` with behavioural metrics computed from trial node sequences. See [Node Analysis — Computed Metrics](#node-analysis--computed-metrics). Rows with unusable paths are flagged and highlighted red.

### Step 4 (end) — NWB Packaging (former step w)

**Script:** `src/nwb/create_nwb.py` — runs **per op folder** in the step-4 worker:

```bash
python create_nwb.py --rat_nr $NWB_RAT_NR --noroot --ip <op parent> --op <op parent> --session_folder <op name>
```

Writes `<op>/Rat<N>_<YYYYMMDD>.nwb` (atomic write via `.tmp.nwb`) or, when step 8 already created the session NWB, appends to it. **On a re-run (e.g. Retrack) the behaviour is replaced**: `Position`, `Metrics`, and — when this run has a source for them — `DLC_Position` and `Trials_Data` are dropped and rewritten; LFP/EMG/motion, sleep scorings and Units are never touched. **Requires `*Coordinates_Full_with_frames.csv`** per session (skipped otherwise). Contents:

- `session_start_time` — tz-aware (Europe/Amsterdam), anchored so that clock-zero round-trips with the unix `Timestamp` column; scalars (`Rat_ID, Date, Repeat, Day, Session, Goal_Node`) from `RecordingMeta.xlsx` row 0 (authoritative — `--rat_nr` is only a fallback).
- `acquisition/lfp` — `TimeSeries` (µV) from `LFP_Output`'s `lfp_data.npy`/`lfp_timestamps.npy` if present.
- `processing/Behavior`:
  - `Position` — one `SpatialSeries` per tracked entity (`Rat`, `Researcher`, `JP_S`, `JP_L`), pixel units, timestamps on the stitched-seconds clock;
  - `DLC_Position` — per-bodypart series (mid-brain-centred), if step d ran;
  - `Metrics` — `region_id`, `extracted_frame_idx`;
  - `Trials_Data` (`DynamicTable`) — per-node-transition rows from the tracker `.txt`, plus **`Trial_start_s` / `Trial_end_s`** (trial windows on the position/spike clock — the *only* trial times comparable with positions; `Trial_start_time`/`Trial_end_time` are on the incompatible behavioural-sync clock);
  - `Trials` (`TimeIntervals`) — **one row per planned trial**, also those in which the rat hardly moved (they have no row in `Trials_Data`): `start_time`/`stop_time` on the position/spike clock, type, start node, goal, put-down node, goal reached, end reason, path. Read it with `nwb.processing["Behavior"]["Trials"].to_dataframe()`; `python trial_table.py <op folder>` adds it to an NWB that exists already.

### Step u — Add Curated Units to NWB

**Script:** `src/nwb/add_units.py --output_folder <op> [--n_jobs N]` (default: [fitted to this computer](#worker-processes-n_jobs))

First [recomputes the curated metrics](#recompute-metrics-after-phy-curation-part-1-of-step-u-formerly-step-r) in every phy folder of the session, then writes the curated Phy units into the session NWB (in place). If the quality metrics cannot be recomputed, the session is treated like a failed waveform extraction (below): an old `curated_quality_metrics.csv` would put pre-curation units into the NWB. Waveforms are **always extracted**: templates are recomputed from the recording referenced by `phy_export/params.py` (`dat_path` → `processed_binary/`, since the export uses `copy_binary=False`; if that absolute path is stale because the op folder was moved or copied from another PC, the same file is looked up in the sibling `processed_binary/`); cached/stale template files are never trusted. Per-spike waveforms are stored too: up to **1000 spikes per unit** (seeded random sample, so re-runs store the same spikes) on the **unit's own tetrode** (phy `channel_groups.npy` of its best channel), int16 in the recording's units (ADC counts, ×0.195 = µV), gzip-compressed — `units['waveforms'][i]` → `(n_spikes, 4, 90)`, with `waveforms_spike_index` (which of the unit's `spike_times` each row is) and `waveforms_channel_ids` (the tetrode channels, axis-1 order). ~0.2 GB for a 266-unit session. Units columns: `spike_times` (seconds, position clock; duplicated spikes dropped with the same 0.3 ms rule as the metrics), `waveform_mean` (mean over the same sampled spikes), `phy_cluster_id`, `sorting_group`, **`quality_label`** (manual Phy `cluster_group.tsv` — the human truth), **`auto_quality_label`** (automated), all curated metric CSV columns, plus recomputed `firing_rate_hz`, `trough_to_peak_s`, `peak_half_width_s`, `trough_half_width_s`, `acg_tau_rise_ms`, and **`cell_type`**.

**Cell-type rule** (`src/nwb/spike_metrics.py`, CellExplorer + FR gate): *interneuron* if FR > 10 Hz, OR trough-to-peak ≤ 0.425 ms (narrow), OR (trough-to-peak > 0.425 ms AND ACG τ_rise > 6 ms, wide); else *pyramidal*.

> Every run of step u **replaces** the NWB's Units table, so after re-curating in Phy just run **u**. If the metrics or the waveforms fail for any phy folder of the session (e.g. `processed_binary/` deleted), nothing is written, the previous Units table stays, and the step exits with an error — a Units table without `waveform_mean` is never written. (If `processed_binary/` was removed with `processed_binary_tool.py --clean`, rebuild it with `--restore` first.)
>
> HDF5 files never shrink: each re-run of step u (and of step 4 / step 8, which also replace parts of the NWB) leaves the old part's space unused inside the file — ~0.2 GB per step-u re-run. `python src/nwb/compact_nwb.py <op>` rewrites the NWB compactly (with `h5repack` if installed, else pynwb export), checks that every object made it into the copy, and only then swaps it in.
### Step v — Visualize NWB Units

**Script:** `src/nwb/visualize_nwb.py`
```bash
python src/nwb/visualize_nwb.py --output_folder <op> [--bin_cm 5.0] [--smooth 2.0] [--speed 0.05] \
       [--units CID ...] [--no_theta_events]
```
Writes `<op>/visualization/<pfx>summary.pdf` + one `<pfx>Unit_<cid>.pdf` per **good** unit. `--units` restricts which unit PDFs are written (fast iteration); `--speed` is the run-epoch gate applied to all rate maps.
<!-- summary.pdf = one per session; Unit_<cid>.pdf = one per good unit -->
**`summary.pdf`:** CellExplorer classification plane + firing-rate gate → quality-metric histograms → place-field outline overlay of all pyramidal cells → small-multiple rate maps sorted by spatial information.
<!-- page order of each unit PDF: -->
**`Unit_<cid>.pdf` page order:**
1. Unit summary (amplitude vs time, waveform template, stats + classification rule, wide/narrow autocorrelograms)
2. Full-duration spikes-on-path + rate map (all of a unit's maps share one colour ceiling = 0.75× its full-duration peak)
3. One spatial page per trial (goal = gold star, start = green ring)
4. Free-roaming trials again as their own pages; before/after the 2nd free-roaming trial (remapping check, when present)
5. Between-trials maps on the **Researcher** trajectory (the rat is carried between trials, its own tracker freezes)
6. Speed–firing-rate correlation panels
7. **theta_events pages** (`src/nwb/theta_events.py`; skipped by `--no_theta_events`), each split three ways — **goal running** (type-1 trials) / **free roaming** (type-4/5) / **all**:
   - **PETH + classic vertical-tick rasters** (±3 s, 100 ms bins) around **trial start**, **goal arrival** (0.20 m radius, first arrival per goal run with trial-end fallback; every debounced entry in free-roaming) and **bridge entry** (stepping onto one of the long ~0.7 m **inter-island** bridges only — short honeycomb edges don't count). All PETH panels of a unit share one rate scale; rates are coverage-corrected at record edges.
   - **Spike–theta phase coupling** (6–10 Hz, double-plotted histograms, R / Rayleigh p / preferred phase; 0° = theta peak; shared y scale).
   - **Spike–gamma phase coupling** — mid gamma 50–90 Hz and high gamma 90–150 Hz rows (shared y scale).
   - **Session theta–gamma page** — phase–amplitude coupling (18 theta-phase bins, Tort MI) per band + gamma event rates (envelope > mean+2 SD, peak > 3 SD, ≥3 cycles).
   - **Classic phase precession** on the linearised hexmaze: 1-D axis = graph distance to the goal (Dijkstra over the maze graph incl. inter-island corridors); place fields detected in **2-D at ≥35 % of peak** (1-D-only detection is degenerate on a maze where paths converge); every speed-gated *approach* pass through a field is normalised 0 = entry → 1 = exit, all passes and fields pooled into one phase-vs-position plot per split with a circular-linear fit (negative slope = precession).

   Theta/gamma come from the session LFP (NWB `acquisition/lfp`, else the `LFP_Output` export): the rat's `pyr` tetrode from `SLEEP_CHANNELS_<RAT>` (its lowest channel not in `BAD_CHANNELS_<RAT>`, from the runner's `--config`; the same channel step 8 computes theta/delta on) is band-passed 6–10 Hz + Hilbert-transformed. Without a usable pyr tetrode it falls back to the channel with the best theta/delta ratio (6–12 / 1–4 Hz) in a movement-rich block, never a bad one; the LFP maze recording and the spike clock share t = 0 (guarded via `session_boundaries.npy`; an unalignable multi-session export skips the phase pages loudly rather than computing phases on the wrong epoch). Without an LFP export the PETH pages still render.

### Step b — Bayesian Decoder + Video Overlays + Predictive-Coding Test

Runs per session for **both** quality sets `good` and `good+mua`:

1. **`src/nwb/decode_position.py`** — population Bayesian decoding (Poisson likelihood, flat prior; 10 cm bins, 0.5 s time bins, tuning curves and evaluated bins **speed-gated to run epochs** at 0.05 m/s). With `DECODE_LEADS` (default `0 1 3`) it also *predicts the future position* at each lead and compares them cross-validated. Outputs to `<op>/decoding/`:
   - `decoded_<tag>.npz` — full-data lead-0 track (`t` on the stitched-seconds clock, metres) that plot_trials overlays; unprefixed by design.
   - `<pfx>decode_<tag>.pdf` — decoding report + per-trial panels; `decode_leads_<tag>.pdf` + `leads_summary_<tag>.npz` — cross-validated error-vs-lead comparison.
   - `<pfx>trial_unit_metrics_<tag>.csv/.pdf` + NWB scratch table — per-(trial, unit) spatial info / field size / selectivity / FR / decoding error / task performance (`log10(shortest/actual hops)`) / between-node speed, with correlation figures.
2. **`src/nwb/make_videos.py --which decoded`** — one mp4 per goal trial in `<op>/videos/`: the decoded position per lead (jet colours, accumulating dots, "prediction-reach" arrow from the animal) overlaid on the **real annotated behaviour video** (video frame k ↔ `Frame_Index` k, verified). Free-roaming trials are excluded by default.
3. **`src/nwb/predictive_coding.py`** — is a long-lead "prediction" genuine or just behavioural autocorrelation/goal occupancy? Four pages into `<op>/predictive_coding/`: cross-validated neural error vs *persistence*, *constant-velocity* and *behaviour-only* baselines + a spike-shuffle null band (over moving bins); overshoot vs distance-to-goal; decoded-density maps neural vs shuffle; goal-switch density (or a note when the session has a single fixed goal).
4. Once per op: **`make_videos.py --which spikes --quality good`** — per goal trial, the top-20 good pyramidal cells by spatial information, spikes (speed-gated, jet-coloured per unit, FR-ranked perpendicular jitter) accumulated on the real video.

make_videos options: `--which spikes|decoded|both`, `--n_units 20`, `--leads 0 1 2 3`, `--quality good [mua]`, `--exclude_types 4 5`, `--trials N..`, `--stride N` (keep every Nth frame; output fps = source fps / N — fps itself comes from the source video), `--hold_s 0.6`, `--bin_cm 10`, `--time_bin 0.5`, `--no_jitter`, `--fr_offset_px 15`, `--speed_thresh 0.05`.

> The visualisation track (`decoded_*.npz`) is deliberately in-sample (smooth); quote accuracy only from the cross-validated `decode_leads_*.pdf` / `leads_summary_*.npz`.

### Step m — Neural Population UMAP

**Script:** `src/nwb/neural_umap.py` — Gardner/Hermansen (Nature 2022) population embedding: 0.1 s bins, 0.3 s Gaussian smoothing, √-transform, per-neuron z-score, 3-D UMAP (cosine metric), moving bins only (>0.05 m/s), ≤25 000 bins. The runner produces **four embeddings per session**: `good`, `good+mua`, each also pyramidal-only (`--cell_type pyramidal`). Outputs `<op>/umap/<pfx>umap_<tag>{,.pdf,.npz}` with tags `good`, `good_mua`, `good_pyr`, `good_mua_pyr`.

Each PDF has one 3-D page + one 2-D-projections page per colouring (maze-mapped colourings get a maze-key panel): X / Y position, **speed (jet, capped at 0.6 m/s)**, session time, trial number, distance to goal, trial type, **before/after the 2nd free-roaming trial**, **hexmaze node-vs-bridge** (rainbow nodes, grey bridges incl. inter-island corridors), **island** (the maze's 4 hexagon clusters), **1st & 2nd goal run**, **the 3 free-roaming periods**, and **goal + its 3 adjacent nodes** (rest grey).

### Step t — Drive Scan (QC)

**Script:** `src/tools/scan_drive.py`

```bash
python src/tools/scan_drive.py --root <drive-or-folder> [--rat Rat5] [--no-videos] [--deep] [--workers 8]
```

Integrity scan of a raw acquisition drive (`Rat<N>_*/<YYYYMMDD>/...` layout; a bare drive root works too — the scanner auto-locates the folder holding the Rat directories). Checks: (1) every raw camera video (`eye01–eye12`, deduplicated; derived mp4s ignored) decodes (ffprobe, or a pure-python moov/ftyp fallback; `--deep` fully decodes); (2) every session with ephys has **pre + task (maze/mazs/awake/hab) + post**; (3) no zero-byte `.rec`/`logger_raw.dat`. Extra flags: cross-rat-named recordings, copy leftovers, empty recording folders, **split recordings** (a phase recorded in parts after an acquisition-PC crash, including parts nested inside the phase folder). Outputs to the root: `drive_scan.xlsx` (inventory / issues / files + per-animal sheets), `drive_scan_report.md`, `drive_scan_inventory.md`.

> In the pipeline the runner passes the *processing* root; for raw-drive QC run it standalone against the acquisition drive.

---

## Drive Coverage GUI

```bash
scandrive                          # command created by `pip install -e .`
python src/tools/scan_drive_gui.py # same thing, without installing
```

A PyQt6 app ("HexMaze — Drive Coverage Checker") that cross-checks the experiment spreadsheet against what is actually on the drives:

1. **Load roster** — pick the experiment Excel (`Raw` sheet; columns `subject, day, session, Date, Implant`). `Implant=0` → video-only expectation, `Implant=1` → video + pre/task/post ephys.
2. **Add drive folders** (any number; each directly contains the `Rat<N>_*` folders, e.g. `F:\HM_neurons`).
3. **Scan drives** — per expected session: status **OK / PARTIAL / MISSING**, video count, per-phase GB (`✗` absent; red `⚠` = present but *short*, < 0.6× that rat's own per-phase median), split flags, found-in paths. Double-click opens the folder; on MISSING rows it offers the deep search.
4. **Find scattered data…** — deep-search *the whole drive each listed folder is on* for sessions filed in odd places; classifies rows as *elsewhere* / *not-found* / *orphan* (on disk but not in the sheet) / unfiled *video* dumps (auto-assigned to rat+date by rig conventions).

Menu bar: **Fix / Prepare** — *Organize drive…* (pick one of your listed drive folders; roster sessions already on that drive are filed into its `HM_neurons` archive by rename only — data on other drives is listed but never copied or touched), *Reset → raw…* (un-file all camera folders back to per-drive `raw/`), *Fix video names…* (canonicalise `eye<NN>_<date>_<time>.mp4`), *Prepare RecordingMeta…* (write missing tracker metadata files from the sheet); **Reports** — *Summary figure…* (status matrix per rat/repeat), *Preprocess progress…* (per-session pipeline-step completion from the `HM_neuron_preprocess` tree); **Options** — auto-RecordingMeta-after-scan (default OFF; only ever creates missing files), search depth, include system drive.

**Safety model:** every writing action first builds a read-only, colour-coded *plan* and writes nothing until explicitly confirmed; nothing is ever overwritten or deleted; conflicts are skipped for a human. All "Export Excel…" buttons write `.xlsx` workbooks.

---

## Analysis Conventions (clocks, coordinates, gating)

These conventions hold across steps 5/w/u/v/b/m — worth internalising before touching the analysis code:

- **The master session clock** is `stitched_framewise_seconds.csv` → *Seconds From Creation* (renamed to `<date>_Rat<N>_framewise_seconds.csv` when a tracker run finishes; consumers match both). NWB positions, spike times and trial windows (`Trial_start_s/Trial_end_s`, `build_trials`) all live on it; the LFP maze recording starts at its zero. The tracker's `trial_start_time`/`trial_end_time` (RecordingMeta copy) are on a *different*, drifting behavioural-sync clock — never mix them with positions.
- **Positions are joined to the clock by `Frame_Index`** (`process_dataframe.merge_on_frame`), not by row order, so a coordinate file that skips or repeats frames cannot shift later positions in time.
- **Check the behaviour/ephys tie with the data** — `python src/nwb/clock_qc.py <op>` (run at the end of step 4; with `--auto` after step 7). It cross-correlates running speed (video clock) with theta amplitude and population spike rate (ephys clock, both sample/fs) in 2-min windows: a healthy session sits at a constant lag *D* ≈ +0.15 s (theta leads speed; median of 39 well-synced HexMaze sessions). The clock line *D(t)* is the consensus of the windows (the line most windows agree with to 0.3 s), so spurious peaks and a poor theta channel do not move it; a signal is used only when its windows agree along its recording, and the line must be confirmed in 3 of 4 quarters of the session. LFP and spikes share the sample/fs clock, so the signals must agree: two used signals that differ, or an unused signal whose own line contradicts the verdict, give WARN (never repaired; Rat6_20260708: spike rate −0.65 s/h, theta −1.56 s/h, place coding neither). **FAIL**: drift > 0.3 s/h (and > 3 SE) or the lag > 0.5 s off — healthy sessions scatter ±0.11 s/h, and each HexMaze session beyond 0.3 s/h had an odd step-2 frame rate that predicts its drift. **UNKNOWN**: the data cannot tell. Repairs are never applied to WARN/UNKNOWN. `--auto` repairs in place as in step 7 (`--dry-run` decides without writing); `--repair` only writes repaired copies of the framewise CSVs into `<op>/clock_qc/`. The repair is slope-only, anchored where step 2 anchored (slope + offset when that is not enough), and the fit is repeated on the corrected clock (a fast drift can carry late windows beyond the ±25 s search range).
- **Spliced Trodes gaps** (> 100 dropped packets, or timestamp repeats) make `sample/fs` stop matching the Trodes clock; step 7 records them in `<sorting_output>/spliced_gaps.json` and step u warns. Spike/LFP times are not shifted (they stay consistent with each other); check such sessions with `clock_qc.py`.
- **Pixel frame:** everything the tracker writes is in the 1176×712 display frame. **Metre frame:** analyses divide by `SCALE_X = 2352/2/9 ≈ 130.7 px/m`, `SCALE_Y = 1424/2/5 = 142.4 px/m` into a fixed maze box `MAZE_EXTENT = (0–9, 0–5) m`; the y axis is inverted (camera y grows downward). The canonical node map is `src/tools/node_list_new.csv` (98 nodes, 4 islands + homeboxes).
- **Speed gating:** all place-cell analyses — rate maps, spatial information, decoder tuning curves *and* evaluated bins, spike videos, precession passes — use the same run-epoch gate, **0.05 m/s**.
- **Splits:** event/theta/gamma/precession analyses report three columns: *goal running* (type-1 trials), *free roaming* (type-4/5), *all*.
- **Quality:** `quality_label` (manual Phy) is the human truth; `auto_quality_label` is the automated label. Analyses run on `good` (and `good+mua` where noted).
- **Session prefix:** analysis outputs carry a `<Rat>_<YYYYMMDD_HHMMSS>_` prefix so files from different sessions never collide; a few files are deliberately unprefixed because other tools glob for them (`decoded_*.npz`, `leads_summary_*.npz`, `decode_leads_*.pdf`).

---

## Standalone Utilities

| Tool | Purpose |
|---|---|
| `python src/sorter/make_channel_map.py --input_folder <trodes_export>` | Rebuild `channel_map.npy` from `.LFP` filenames alone (column order identical to `lfp_data.npy`; sanity-checks against it when present) |
| `python list_drive.py <root> [--files] [--depth 6]` | Dump a drive/folder tree (+sizes) to a text file for debugging |
| `python src/tools/define_maze_roi.py --video stitched.mp4 [--frame N]` | Redraw the maze polygon (`src/tools/maze_roi.txt`) after a camera change |
| `python src/tools/gpuslot.py [--measure]` | Show / re-measure the machine's NVENC session limit |
| `python src/tools/vcodec.py [w h]` | Show which encoder the pipeline would pick at a given frame size |
| `python src/sorter/readTrodesExtractedDataFile3.py --info <file.dat>` | Inspect a Trodes `.dat` without loading it |

---

## Tracker — How It Works

`src/tracker/TrackerYolov11.py` is based on [genzellab/HM_RAT](https://github.com/genzellab/HM_RAT) and is built around a per-frame detect → classify → update-state loop.

### Model

The YOLOv11 model was trained on a custom dataset labeled by the authors specifically for this setup — rat body, rat head, and researcher detections in a hex maze environment.

**Dataset:** [box_hm_rat on Roboflow Universe](https://universe.roboflow.com/rathm-wjck3/box_hm_rat) *(self-labeled)*

[![Download Dataset](https://app.roboflow.com/images/download-dataset-badge.svg)](https://universe.roboflow.com/rathm-wjck3/box_hm_rat)

### Detection (`cnn()`)

Every frame is passed through YOLOv11 at confidence threshold 0.7 and input size 1280 px. The model outputs three classes:

| Class | Used for |
|---|---|
| `head` | Boxes drawn (cached) only; not counted, does not affect position |
| `rat` | Position tracking — the body centroid drives all trial logic |
| `researcher` | Trial-trigger and force-end logic |

**Maze ROI gating** — rat detections are restricted to the maze polygon (`src/tools/maze_roi.txt`); researcher detections are deliberately unrestricted (they work outside the maze). The ROI records the resolution it was drawn at and the tracker refuses to start on a mismatch with `DISPLAY_SIZE` (1176×712) — redraw with `define_maze_roi.py` rather than editing.

**Motion-based skip** — Before running YOLO, a frame-difference check (Gaussian blur, absolute diff, dilation, changed-pixel count) skips YOLO below 500 changed pixels; cached bounding boxes are redrawn so the display never flickers. When YOLO runs and finds detections the cache updates; when it finds nothing the cache is left in place.

**Rat position** — highest-confidence `rat` box centroid; `last_rat_pos` fallback so the state machine never stalls.

**Researcher selection** — of all `researcher` boxes, the one closest to the rat's active position is used for proximity checks.

### Trial State Machine

```text
WAITING  (start_trial=True, record_detections=False)
    │  rat centroid within 60 px of start node
    ▼
ACTIVE   (record_detections=True)
    │  end condition met (see trial types below)
    ▼
INTER-TRIAL  (start_trial=False, record_detections=False)
    │  TrigA: researcher within 300 px of rat, or
    │  TrigB: researcher covering the start node (≤ 40 px)   →  back to WAITING
```

#### Trial types and end conditions

| Type | Label | End condition |
|---|---|---|
| 1 | Normal | Rat centroid ≤ 25 px from goal node |
| 2 | NGL | Rat visited goal (≤ 20 px) AND 10 minutes elapsed |
| 3 | Probe | ≥ 2 min elapsed AND researcher ≤ 600 px from goal AND rat ≤ 25 px from goal |
| 4–6 | Special NGL | Same as NGL; 10-minute inter-trial lockout measured **from the special trial's start** |

**Researcher-proximity end** — applies to **all** trial types: the trial ends when the closest researcher comes within 150 px of the rat, but only once *armed* (the researcher must first have been >150 px away during the trial) and only after a per-type minimum time — 5 s for types 1/2, 10 min for types 3–6. Suppressed in schedule-only end mode.

**`Did_Not_Reach` trials** — the column is read, but it currently has **no effect on trial ending**: an intended "rat picked up" end (researcher ≤ 60 px for a cumulative 1 s, goal-reach disabled) exists only in a shadowed duplicate of `object_detection` and never runs — the goal-reach end still fires for DNR trials.

**Force-end fallbacks:**

- Closest researcher to the **goal** within 50 px for 10 continuous seconds → trial ends.
- Closest researcher to the **goal** within 160 px for 30 continuous seconds → trial ends (probe immunity and unnormal-interval rules apply).

**Unnormal intervals** — Time windows in the `Unnormal_Intervals` column (`trial_num:start_min-end_min`) suppress the goal-reach ends and the 160 px/30 s researcher-at-goal force-end during the window. The 50 px/10 s force-end and the researcher-near-rat end still fire.

**Inter-trial lockout** — After a type-4/5/6 trial, the next trial cannot start until 10 minutes have elapsed **from the start of the special trial**. A countdown overlay shows the remaining time; the researcher-proximity trigger is blocked until the lockout expires.

#### Time-locked special trials

A row's `Special_Trials` cell can specify when a trial unlocks: `trial_num@MM:SS` (e.g. `3@5:30`; **format the cell as Text** or Excel eats the trial number). The schedule check runs once per frame after the detection/trial-state logic, and only while a trial is active.

| Phase | Behavior |
|---|---|
| Before unlock time | Trial N's start node is gated — even if the rat sits on it, nothing triggers. The active trial keeps running normally. |
| Unlock time arrives, earlier trial still active | The earlier trial is force-ended (`"forced by special trial schedule"`). |
| After force-end | `start_trial` is armed directly (TrigA/TrigB bypassed); the type-4/5/6 lockout is still enforced. |

**Schedule-only end mode.** When a trial's *next* trial number is in the schedule, four end paths for the current trial are suppressed (NGL timeout, researcher-near-rat, researcher-at-goal timers, unnormal-interval timeout) so the schedule force-end can take over. The plain goal-reach end (type 1) and the probe-complete end are **not** suppressed and can still finish the trial early.

**Scheduled-trial minimum duration** — a trial started by schedule blocks all end triggers for its first 5 seconds.

**`Special_Trials_End`** — a separate column of `trial_num@MM:SS` **termination** locks: `end_trial()` refuses every end path for that trial before the scheduled time (logged `[END-LOCK]`), then force-ends it at that time (`"forced by end schedule"`).

Multiple time-locked trials can coexist; a plain trial number with no `@TIME` is accepted as a marker with no runtime effect. The loaded schedule is printed at session start, and each force-end is logged with session seconds.

### Node Logging

On every active frame, the rat centroid is checked against the maze nodes — radius 20 px for ordinary nodes, **26 px for the current goal node**; on a goal-reach end the goal node is appended to the path if not already last. Node visits carry the synchronized timestamp from the framewise CSV; consecutive duplicates are de-duplicated.

### Velocity Calculation

After each trial, segment velocities are computed from the (timestamp, node) sequence: `speed = segment_length / time_difference` [m/s]. Segment lengths use a hardcoded bridge table for cross-island distances (e.g. 1.72 m for 121→302) and default to 0.30 m for intra-island segments.

### RecordingMeta output columns

A copy of `RecordingMeta.xlsx` is written to the output folder with these per-trial columns appended:

| Column | Description |
|---|---|
| `paths` | Comma-separated visited node IDs |
| `delay` / `active_time` | Trial duration in seconds (start-node entry → end condition) |
| `avg_speed` | Total path distance ÷ total path time (m/s) |
| `avg_between_node_speed` | Mean of per-segment speeds (m/s) |
| `trial_start_time` / `trial_end_time` | Sync timestamps (s) — behavioural-sync clock, **not** comparable with NWB position timestamps |

Framewise timestamp CSV priority: `stitched_framewise_seconds.csv` → `<date>_Rat<id>_framewise_seconds.csv` → `stitched_framewise_ts.csv` → `<date>_Rat<id>_framewise_ts.csv` (seconds clock preferred; both files are session-prefixed at the end of each run).

### Tracker — Modifications from Original

Based on [genzellab/HM_RAT](https://github.com/genzellab/HM_RAT). Key changes:

- Detection backend replaced with YOLOv11 (Ultralytics); rat position uses the `rat` body class only
- Maze-ROI spatial gating of rat detections with fail-fast resolution checking
- Extended trial state machine: NGL variants (types 4–6), researcher-proximity trigger/arming and force-end timers, inter-trial lockout, time-locked start (`Special_Trials`) and end (`Special_Trials_End`) schedules, `Did_Not_Reach` pickup-end handling
- Per-trial metrics written back into a copy of `RecordingMeta.xlsx`
- Motion-based YOLO skip with cached bounding-box redraw; threaded video writer

---

## Node Analysis — Computed Metrics

`src/node_analysis/hex_maze_analysis.py` processes `.xlsx` trial files and appends computed columns (values written into existing headers when present — legacy header aliases accepted — else appended; flagged rows highlighted red).

### Maze structure

96 nodes across 4 islands (101–124, 201–224, 301–324, 401–424) plus 2 homeboxes (501, 502). Two graphs are pre-computed: the full **node graph** and a 4-node **island graph**.

### Required input columns

| Column | Description |
|---|---|
| `path_to_reach` | Comma-separated node IDs of the full path |
| `start_node_n` / `goal_node_n` | Start / goal node IDs |
| `start_island_n` / `goal_island_n` | Island numbers (1–4) |
| `seq_islands` | Comma-separated island sequence visited |
| `exclude_trial` | `0` = include in Step 2; anything else = skip |
| `comment` | Used as the `flag` message when `path_to_reach` is empty |

### Distance metrics

| Column | Formula |
|---|---|
| `distance_start_goal_island` | `island_graph_distance(start, goal) + 1` |
| `distance_start_goal_nodes` | `node_graph_distance(start, goal) + 1` |

### Path length metrics

| Column | Description |
|---|---|
| `path_length_start_goal_nodes_node_hit` | `len(path)` — total nodes visited |
| `path_length_start_goal_island_node_hit` | `len(seq_islands)` — total island entries |
| `path_length_start_goal_island_island_hit` | `len(set(seq_islands))` — unique islands visited |
| `norm_path_length_…` (×3) | Each of the above ÷ its optimal distance |

### Core behavioral metrics (Step 1)

| Column | Description |
|---|---|
| `shortest_path` | Minimum hops between start and goal node |
| `n_nodes_visited` | Total nodes visited including revisits |
| `food_reached` | `1` if goal appears among the last two path nodes |
| `eat_on_1_encounter` | `1` if the last path node is exactly the goal |
| `dist_tra` | Edges traveled; sentinel `99` if food not reached |
| `dt_rel_sp` | `dist_tra / shortest_path` (1.0 = optimal) |
| `dt_min_sp` | `dist_tra − shortest_path` |
| `dir_run_mat_perf` | `1` if food reached AND path length equals `shortest_path` |
| `node_choices_binary` | Per-step `0`/`1`: `1` = step minimised remaining distance to goal |
| `perc_correct_choices` | `(sum of 1s / total steps) × 100` |

### Goal-island entry metrics (Step 2)

Computed from the last bridge crossing into the goal island (a step where consecutive node IDs differ by ≥ 50). Skipped when `exclude_trial != 0`.

| Column | Description |
|---|---|
| `isl_node_in` | Node on the DEPARTURE side of the last island crossing (the node before the ≥50-id jump); entry metrics are measured from it |
| `isl_short_path` | `node_graph_distance(isl_node_in, goal) + 1` |
| `isl_dt_trav` | Nodes from island entry to end of path |
| `perf_in_island` | `isl_dt_trav / isl_short_path` |

---

## Metadata (RecordingMeta.xlsx)

Per-session and per-trial input for the tracker (template: `examples/RecordingMeta.xlsx`; filling guide: `docs/RecordingMeta_README.md`). The original file is never modified — the tracker writes a copy to the output folder.

| Column | Description |
|---|---|
| `Rat_ID` / `Date` / `Repeat` / `Day` / `Session` | Session identity (also authoritative for the NWB) |
| `Num_Trials` | Total trials in the session |
| `Start_Min` / `Start_Sec` | Optional: start the video at this offset |
| `Stop_Min` / `Stop_Sec` | Optional: stop processing at this offset |
| `Start_At_Trial_Num` | Optional; only takes effect together with `Start_Min`/`Start_Sec`, and only relabels the trial number — start/goal/type rows are NOT skipped ahead |
| `Start_Nodes` / `Goal_Node` | Per-row start / goal node IDs |
| `Trial_Type` | Per-row trial type (1–6) |
| `Special_Trials` | `3` or time-locked `trial_num@MM:SS` start schedule (**cell must be Text**) |
| `Special_Trials_End` | `trial_num@MM:SS` termination locks: no end path fires before the time, force-end at it (**cell must be Text**) |
| `Did_Not_Reach` | Read by the tracker but currently has **no effect** on trial ending (the intended pickup-end is dead code — see Tracker section) |
| `Unnormal_Intervals` | Immunity windows per trial (`trial:start_min-end_min`) |

---

## Troubleshooting & Docs

`docs/` contains: `ERROR_REFERENCE.md` (exact error message → cause/fix), `TROUBLESHOOTING.md` (LED sync), `TROUBLESHOOTING_EPHYS.md` (sorting/LFP), `TROUBLESHOOTING_PIPELINE.md` (per-step), `TROUBLESHOOTING_SETUP.md` (env/config), `RecordingMeta_README.md`, and the experiment protocol.

Tests: `python -m pytest tests` — the step-2 clock fit (simulated missed/spurious blinks, clock jumps), the frame-index join, the clock QC (spurious windows, a useless signal, patchy coverage, drift beyond the search range), the in-place repair of a synthetic op folder (every file re-timed, other cells and CRLF kept, idempotent), the runner's tree mode (session folders below a renamed tree, classic targets unchanged, step order, jobs in parallel up to `POST_JOBS` with failures reported) step l on synthetic NWBs (stub replaced, 30 kHz stamps restamped + resampled, everything else bit-identical, dry run / step-8 LFP left alone), the step-8 backfill's stamp check (30 kHz stamps packaged at the rate the spikes imply, right stamps kept, unverifiable ones refused) and the GUI's session-tree presets and jobs panel, the quality check's ISI gate (ratio or fraction; needs spikeinterface ≥ 0.104 for the labelling part), and step u recomputing the curated metrics before it writes the units (stale quality metrics write nothing; an old `r` runs `u`), the Phy auto-curation on a synthetic tetrode export (the recluster is deterministic, training targets follow the curated spikes, a redo replaces a curated folder's curation without a backup and step 7 curates the exports it does not sort again (`AUTO_CURATE_REDO=0` leaves them alone), a full run writes a consistent curation; a model waveform is measured against the action potential rules, every piece gets its own action potential from the recording, and without the recording the keep model decides without them; needs scikit-learn), the old steps `c` (ignored) and `a` (runs step 7), the worker processes following the computer (cores and RAM of a pretend machine, shared between jobs side by side, `N_JOBS` forcing a number), and `processed_binary/` written by worker processes (the same bytes and the same shared-noise summary as with one; a recording held in memory gets one; failing workers fall back to one; needs spikeinterface). numpy/scipy/pandas only; no OpenCV or data needed (the LFP tests run when h5py/pynwb are installed, the GUI tests with PyQt6).

Quick pointers:

- **Sync fails / wrong LED** — `SYNC_DEBUG=1` and inspect `sync_debug/`; pin the LED with `led_crop_override.txt` / `led_ica_override.txt`; adjust `SYNC_START_SEC`.
- **Compression/stitching falls back to CPU** — check `python src/tools/gpuslot.py` and `python src/tools/vcodec.py 2352 1424`; force `FFMPEG_VCODEC=libx264` to rule the GPU out.
- **Phy can't show raw traces** — `processed_binary/` was deleted; re-run step 7 (this wipes curation) or restore it.
- **Step u "waveforms could not be extracted"** — the phy recording (`processed_binary/traces_cached_seg0.raw`) is missing; restore it or re-run step 7. The NWB keeps its previous Units table.
- **Theta/phase pages missing in step v** — no `LFP_Output` for that session, or an unalignable multi-session LFP export (the log says which).
- **macOS `._*` AppleDouble files on SMB shares** — harmless; every consumer in the pipeline skips them.

---

## License

See [LICENSE](LICENSE).
