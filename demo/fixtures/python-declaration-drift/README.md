# data-pipeline (ReproLens demo)

The requirement (`>=3.10`) is satisfied, so the gate passes, but developers use
Python 3.12 (`.python-version`) while CI tests 3.10. ReproLens reports the drift
as a warning: behaviour can differ between the two versions.
