"""Read Athena CC200 tabular .1D files with File and Sub-brick metadata."""

from pathlib import Path

import numpy as np


def roi_columns(path: Path) -> tuple[str, ...]:
    with path.open('r', encoding='utf-8-sig', errors='replace') as stream:
        header = [column.strip() for column in stream.readline().rstrip('\r\n').split('\t')]
    if len(header) != 192 or header[:2] != ['File', 'Sub-brick']:
        raise ValueError(f'Expected File, Sub-brick and 190 ROI columns: {path}')
    names = tuple(header[2:])
    if len(set(names)) != 190 or not all(name.startswith('Mean_') for name in names):
        raise ValueError(f'Unexpected or repeated ROI names: {path}')
    return names


def load_athena_1d(path: Path, max_rows: int | None = None) -> np.ndarray:
    roi_columns(path)
    array = np.loadtxt(path, delimiter='\t', skiprows=1,
                       usecols=range(2, 192), max_rows=max_rows, ndmin=2)
    if array.ndim != 2 or array.shape[1] != 190 or not np.isfinite(array).all():
        raise ValueError(f'Invalid 190-column numeric time series: {path}')
    return array
