# TSF-A: temporal stability as a reliability channel for motion descriptors

Code, protocol and results of the article

> J. A. Putra, N. Suciati, C. Fatichah, and D.Adni, "Temporal stability as a low-cost reliability channel for compact optical-flow motion descriptors in resource-constrained action recognition",  submitted to *Result in Engineering*, 2026.

Hand-crafted optical-flow descriptors are cheap and interpretable, but they trust every flow vector equally. TSF-A keeps the
descriptor of the raw flow and appends, for each grid cell, how stable the flow is over the neighbouring frames:

$$C = \exp\!\left(-\frac{d}{\max(\lVert F\rVert,\ \sigma_f) + \varepsilon}\right), \qquad J = \{-2,-1,1,2\},\ \sigma_f = 0.5,$$

where $d$ is the mean deviation of the flows of the neighbouring frame pairs, warped along $F$, from $F$. The descriptor
SDMD 3x3 (per cell: mean and standard deviation of the magnitude, direction entropy, 8-bin magnitude-weighted direction
histogram; 99 values) is extended with the 9 cell means of $C$ (108 values per position, 216 per clip after mean and
standard-deviation pooling over 25 positions).

## Main results (official splits 1-3, RBF-SVM, 95 % cluster-bootstrap CI over source videos)

| | UCF101 Farneback | UCF101 RAFT | HMDB51 Farneback | HMDB51 RAFT |
|---|---|---|---|---|
| SDMD 3x3 | 34.72 | 30.83 | 18.46 | 15.66 |
| TSF-A | 37.31 | 32.86 | 19.94 | 17.34 |
| TSF-A - SDMD (points) | +2.60 [1.99, 3.18] | +2.03 [1.48, 2.57] | +1.49 [0.67, 2.24] | +1.68 [0.84, 2.57] |

On MPI Sintel the confidence separates erroneous flow vectors (end-point error > 1 px) from correct ones with an AUROC
of 0.80 (Farneback) and 0.86 (RAFT), also among vectors of equal magnitude. The channel adds 0.12 ms per position on a GPU.
All numbers of the article are in [`results/`](results).

## Repository layout

| Path | Content |
|---|---|
| `tsf_paper/motion.py` | flow estimators (Farneback, RAFT-large), confidence $C$, forward-backward confidence, SDMD, HOOF, MBH, TSF blend |
| `tsf_paper/extract.py` | 25 positions per clip, all descriptors of a clip |
| `tsf_paper/analyse.py` | RBF-SVM, logistic regression, BiLSTM; McNemar with Holm correction; paired (cluster) bootstrap |
| `tsf_paper/sintel.py` | validation of $C$ against ground-truth flow error on MPI Sintel |
| `tsf_paper/degrade.py`, `extra.py` | controlled degradations, SDMD ablation, per-descriptor SVM tuning, paired degradation tests |
| `tsf_paper/deep.py` | frozen R(2+1)D-18 clip embeddings (complementarity experiment) |
| `tsf_paper/speed.py` | timing of every stage on GPU and CPU |
| `tsf_paper/figures.py` | all figures and LaTeX tables |
| `run_paper.py` | command-line entry point (one step per call, resumable) |
| `examples/describe_video.py` | TSF-A descriptor of one video |
| `notebooks/` | Google Colab notebooks used for the article (instructions in Indonesian) |
| `results/` | result tables of the article (CSV) |

## Installation

```bash
git clone https://github.com/januaradip/TSF-A
cd TSF-A
pip install -r requirements.txt
python examples/describe_video.py some_video.avi          # Farneback, CPU
python examples/describe_video.py some_video.avi --raft   # RAFT-large, GPU recommended
```

## Reproducing the article

Every step is resumable and can be split over several machines (`--shard k/n`, `--role`). `WORK` is any folder with
enough space (about 30 GB); UCF101, HMDB51 and their official splits are downloaded in `fetch` (or taken from the
folders given with `--roots`).

```bash
python run_paper.py --work WORK --step fetch
python run_paper.py --work WORK --step extract --backbones farneback raft --shard 0/4   # ... up to 3/4
python run_paper.py --work WORK --step check                   # file check, cache, re-computation of 20 clips
python run_paper.py --work WORK --step analyse --kinds svm lr lstm
python run_paper.py --work WORK --step deep                    # R(2+1)D-18 embeddings (GPU)
python run_paper.py --work WORK --step analyse --kinds x11 x12
python run_paper.py --work WORK --step degrade
python run_paper.py --work WORK --step extra --role 1          # Sintel, ablation, SVM tuning (role 2 in parallel)
python run_paper.py --work WORK --step audit                   # cluster bootstrap, CPU timing
python run_paper.py --work WORK --step tertiles
python run_paper.py --work WORK --step speed
python run_paper.py --work WORK --step figures
python run_paper.py --work WORK --step status
```

On Google Colab, `notebooks/00_step_by_step.ipynb` runs the same steps one at a time; notebooks 01-04 split the full
run over four parallel sessions and 05-08 add the experiments requested in review. The work folder is placed on
Google Drive so that interrupted sessions resume where they stopped.

| Notebook | Runtime | Content |
|---|---|---|
| 00_step_by_step | GPU / CPU | every step, chosen in a settings cell |
| 01-04_parallel_role* | 2 GPU + 2 CPU | full run in four parallel sessions |
| 05-06_extra_experiments | GPU + CPU | MPI Sintel validation, SDMD ablation, SVM tuning, paired degradation tests |
| 07_cluster_bootstrap_and_cpu_timing | CPU | confidence intervals over source videos, CPU timing |
| 08_tertiles_cluster_bootstrap | CPU | camera-motion tertiles with cluster bootstrap |

## Protocol in short

* UCF101 and HMDB51, official splits 1-3, all available clips; 240 x 320 frames, 25 positions per clip.
* Farneback (OpenCV) and RAFT-large (torchvision) flow.
* Decision rule fixed before the experiments: a variant is better than SDMD if, with the RBF-SVM, the mean difference
  is at least one point and its CI lies above zero on both datasets, for at least one flow estimator.
* Paired comparisons on the same test clips: exact McNemar test per split with Holm correction, and a paired bootstrap
  (2,000 resamples) of the three splits pooled that resamples whole source videos.

## Citation

```bibtex
@article{putra2026tsfa,
  author  = {Putra, Januar Adi and Suciati, Nanik, Fatichah, Chastine, and Adni, Dini},
  title   = {Temporal stability as a low-cost reliability channel for compact optical-flow motion descriptors in resource-constrained action recognition},
  journal = {Result in Engineering},
  year    = {2026},
  note    = {submitted}
}
```

## Acknowledgement and license

The first author's doctoral study is funded by the Indonesia Endowment Fund for Education (LPDP). Code under the MIT
License (see `LICENSE`). UCF101, HMDB51 and MPI Sintel are subject to their own terms of use and are not redistributed here.
