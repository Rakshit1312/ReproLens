# invoice-service (ReproLens demo)

Works on the developer's laptop (Python 3.12) but CI installs Python 3.9,
which is below `requires-python = ">=3.11"`. `pip install` refuses the package
and `import tomllib` would fail anyway. ReproLens flags this before CI runs.
