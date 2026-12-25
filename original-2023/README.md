# Code of 2023

These files are a record of the special project of 2023 and are not used by the new code. They need input files that are not in this repository. The MAML training of the [report](../docs/report-2023.pdf) is not among them, and neither is the logarithm that the report applies to the power maps, so its results cannot be reproduced from here.

A review in December 2026 found these errors in the files. Whether the results in the report were made with the same version is not known.

| Error | Where | Effect |
|---|---|---|
| The column `IR-drop` was used as the drop. In the one input file that was kept, it is the voltage that is left of the 0.95 V supply | `dataset_wo_time.py` | The network learns a high value where the drop is small, and the maximum of a tile picks the cell with the smallest drop |
| Input windows are cut as (y, x) from maps stored as (x, y) | `dataset_wo_time.py`, `Get_input` | Windows and labels belong together only on the diagonal of the chip |
| Width and height are exchanged | `dataset_wo_time.py` | On a chip that is not square, some cells get no label |
| Each cell is painted one row and one column too large | `dataset_wo_time.py`, `Decomp` | The power maps are 2.09 times too high on average for that file |
| Only the first 1,000 of 223,829 cells are used | `dataset_wo_time.py`, `Decomp` | All other tiles have the label 0 |
| One batch normalization layer serves two convolutions | `model.py` | Its statistics mix two layers, so the network behaves differently after training |
| The validation designs are also used for training | `train_wo_time.py` | The error on unseen designs is not measured |

The input file and three example scripts were removed because their origin is not documented. In one of these scripts the evaluation computes `0.95 - value`, which shows that the column holds the remaining voltage. The outputs of the notebook were removed for the same reason.
