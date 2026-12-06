# Edge AI Inference Latency on NVIDIA Jetson: What Release-Jitter Telemetry Supports

CS531 Data Science, individual final project, Yuan Ze University (M.S. Intelligent Manufacturing and Automation).
Author: Mohd Fayaz (范亞德). Instructor: Anal Paul.

## What this project does
Analyses a 100,000-cycle MobileNet release-jitter trace from the
[jetson-latency-lab](https://github.com/dankang21/jetson-latency-lab) archive
(bulk traces: Zenodo, doi:10.5281/zenodo.21236659) and asks what the jitter telemetry alone can support:
stationarity tests, ARMA models, lag regressions, rolling-origin evaluation against an honest baseline,
periodic-pattern checks (ACF, periodogram, phase blocks, event gaps) and a block-bootstrap A/B pilot.

## Layout
| Path | Content |
|---|---|
| `*.py` | ten analysis scripts (run order below) |
| `full_results/tables`, `full_results/figures` | outputs written by the scripts |
| `pictures/` | figures used in the report |
| `report/` | `main.tex`, `bibliography.bib`, compiled PDF |
| `dataset/original/` | **not committed**: download the archive here |

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place the archive under dataset/original/jetson-latency-lab/results
```

## Run order
```bash
for s in part1 part2 diag_and_figs extra_checks extra_checks2 \
         rolling_eval lag_structure seasonal_check event_gaps final_summary
do python3 "$s.py" || break; done
```

## Build the report
```bash
cd report && xelatex main && bibtex main && xelatex main && xelatex main
```
(XeLaTeX is needed for the Chinese name.)

## Data note
The raw traces belong to the original authors and are not redistributed here.
