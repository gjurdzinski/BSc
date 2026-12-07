# Toolchain for this 2016 project, added during the 2026 cleanup.
# - Python 2.7: the preprocessing scripts in scripts/ are Python 2 only
# - gcc + make (included in the base image): build the GloVe C tools on Linux
# - numpy 1.16.6 (last release for Python 2): GloVe/eval/python/*.py, scripts/sum_vectors.py
FROM python:2.7.18-buster

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN pip install --no-cache-dir --no-python-version-warning numpy==1.16.6
