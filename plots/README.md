# Reproducing the figures

Run from the repository root in the [plot environment](../README.md#figures). The print versions use Ghostscript (`gs`) to convert PDF text to outlines.

| Command | Output under `plots/output/` |
|:--|:--|
| `python plots/draw.py` | Both camera-ready figures in PDF and PNG |
| `python plots/draw.py radar` | `radar_seven_9pt` |
| `python plots/draw.py method` | `method_9pt` |

![Seven-metric comparison for the dense student and baselines](../assets/radar.png)

[The CSV](scores.csv) stores the reported scores before plotting. The radar uses the dense student (`CARE-OPD pt2`). Each radius is `clip((score − base) / (outer − base), 0, 1)^1.2`, where `base` is the SD3.5-Medium score on that axis. The [upper display limits](plot_radar_9pt.py) were reconstructed from the original figure. Values outside the displayed range are clipped. Read numerical comparisons from the CSV.

[Figure 2](plot_method_9pt.py) draws the training diagram and its background gradient directly in Matplotlib.
