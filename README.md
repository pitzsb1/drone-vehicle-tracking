# UAVDT Vehicle Detection, Tracking, and Trajectory Analysis

This project studies vehicle detection, multi-object tracking, camera motion compensation (CMC), and image-plane trajectory analysis using UAVDT drone imagery.

## Current status

The workflow covers data preparation, YOLO11s training, ByteTrack, camera motion compensation, trajectory analysis, and test-set evaluation. See the [final report](reports/cv-final-report.md) and the [reproduction guide](docs/reproduction_guide.md). The [project summary](docs/project_final_summary.md) links to the experiment settings and limitations.

## Project layout

```text
drone-vehicle-tracking/
├── data/
│   ├── uavdt/            # Original images, annotations, and archives (local)
│   ├── processed/yolo/   # Converted YOLO dataset (local)
│   └── splits/           # Versioned train, validation, and test sequences
├── docs/                 # Reproduction guide, settings, and research notes
├── models/
│   ├── pretrained/       # Downloaded base weights (local)
│   └── trained/           # Training checkpoints (local)
├── notebooks/            # Stage notebooks 00–06 with saved outputs
├── outputs/              # Experiment artifacts by stage (local)
├── reports/              # Proposal, interim, final, and reference reports
├── src/                  # Tracking and camera motion compensation modules
├── requirements.txt
└── README.md
```

## Workflow

1. `00_overview` — inspect UAVDT images and labels.
2. `01_preprocessing` — create sequence-level splits and YOLO labels.
3. `02_detection` — train and evaluate YOLO11s vehicle detection.
4. `03_tracking` — associate detections with ByteTrack.
5. `04_cmc` — compensate for drone camera motion.
6. `05_trajectory` — compute and visualize vehicle trajectories.
7. `06_evaluation` — compare detection, tracking, and trajectory metrics.

## Environment

Create an environment from `requirements.txt`, then open the overview notebook from the project root:

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/00_data_overview.ipynb
```

All seven notebooks locate the project root by finding `requirements.txt` and `src/uavdt_tracking.py` above or in the kernel's working directory. Launch Jupyter from the repository root. The checkout directory can have any name.

The saved notebook outputs show the original runs. Running cells can create or replace local experiment files, and the detection and evaluation notebooks can start expensive computation. Open the notebooks to inspect existing outputs and consult the reproduction guide before rerunning any stage.

## Data policy

Keep the original material in `data/uavdt/`. Git includes the seven notebooks with their saved outputs, Python modules, sequence splits, documents, and empty directory markers. Raw UAVDT data, derived datasets, weights, generated experiment outputs, local environments, and credential files stay local.
