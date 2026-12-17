"""Cross-site classification and attribution analysis on ADHD-200."""
from pathlib import Path
import os
import hashlib
import json
import platform
import shutil
import zipfile

import numpy as np
import pandas as pd
import sklearn
import scipy
import torch

from study.ingest import build_manifest
from study.prepare import prepare, load_timeseries
from threadpoolctl import threadpool_limits
from study.fit import ARCH
from study.folds import validate
from study.connectivity import shrink
from study.checks import preflight
from study.explain import I, J
from study.report import report

from kernels import extend, check_kernel
from graphics import update_figures


ROOT = Path(os.environ.get("ADHD200_ROOT", Path.home() / "ADHD-200")).expanduser()
SEEDS = (2026, 2027, 2028)
EPOCHS = 25
WINDOW = (24, 4, 3)
VARIANTS = tuple(ARCH)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Device', torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU', flush=True)
    if not ROOT.is_dir():
        raise FileNotFoundError(f'ADHD-200 data directory missing: {ROOT}')
    base = ROOT / 'analysis_outputs_final'
    check_kernel()
    preflight(device)
    manifest = build_manifest(ROOT, base)
    settings = dict(seeds=SEEDS, epochs=EPOCHS, window=WINDOW, variants=VARIANTS,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    torch=str(torch.__version__), sklearn=sklearn.__version__,
                    scipy=scipy.__version__, device=device)
    here = Path(__file__).resolve().parent
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in [*sorted((here/'study').glob('*.py')), manifest]:
        digest.update(path.read_bytes())
    for filename in pd.read_csv(manifest).timeseries:
        digest.update(Path(filename).read_bytes())
    for path in sorted(here.glob('*.py')):
        digest.update(path.read_bytes())
    out = base / digest.hexdigest()[:16]
    out.mkdir(exist_ok=True)
    print('Run', out, flush=True)
    for name in ('manifest.csv', 'cohort_audit.csv', 'scan_selection.csv', 'ignored_files.csv',
                 'unmatched_phenotypes.csv', 'unmatched_roi_files.csv'):
        shutil.copyfile(base/name, out/name)
    prep = out / 'prepared'
    if not (prep/'complete').exists():
        prepare(out/'manifest.csv', prep, length=WINDOW[0], step=WINDOW[1], segments=WINDOW[2])
        (prep/'complete').touch()
    meta = pd.read_csv(prep/'subjects.csv', dtype={'subject': str})
    graphs = np.load(prep/'graphs.npy', mmap_mode='r')
    y, sites = meta.label.to_numpy(int), meta.site.to_numpy(int)
    eligible = sorted(int(s) for s in np.unique(sites) if len(np.unique(y[sites == s])) == 2)
    if len(eligible) < 3 or len(meta) != len(graphs) or meta.subject.duplicated().any():
        raise ValueError('Check prepared cohort, IDs and two-class site counts')
    print(pd.crosstab(meta.site, meta.label), flush=True)
    print('Sites used in all models', eligible, flush=True)
    static = np.empty((len(meta), len(I)), dtype=np.float32)
    corr = np.empty((len(meta), 190, 190), dtype=np.float64)
    for idx, path in enumerate(meta.timeseries):
        series = load_timeseries(Path(path))
        corr[idx] = shrink(series)
        r = np.corrcoef(series, rowvar=False)[I, J]
        static[idx] = np.arctanh(np.clip(r, -.999, .999))
    if not np.isfinite(static).all():
        raise ValueError('Invalid full-scan correlations')
    combined, maps, audit = validate((graphs, (static, corr), meta), eligible, out, settings)
    print('Fitting cross-site kernel models', flush=True)
    extra, audit_rows, search = extend(meta, graphs, static, eligible, out, combined, SEEDS)
    combined = pd.concat([combined, extra], ignore_index=True)
    audit = pd.concat([audit, pd.DataFrame(audit_rows, columns=audit.columns)], ignore_index=True)
    if combined.model.nunique() != 14 or not np.isfinite(combined.score).all():
        raise ValueError('Check final scores and model coverage')
    combined.to_csv(out/'predictions.csv', index=False)
    paper = out/'paper'
    paper.mkdir(exist_ok=True)
    search.to_csv(paper/'kernel_selection.csv', index=False)
    settings['models'] = sorted(combined.model.unique().tolist())
    settings['version'] = 'V5 plus multi-kernel extensions'
    audit.to_csv(paper/'thresholds.csv', index=False)
    settings.update(scales=[24, 'min(48,half)'], exploratory=True)
    settings.update(evaluable_sites=eligible, run_id=out.name)
    (paper/'settings.json').write_text(json.dumps(settings, indent=2))
    report(combined, maps, paper, prep, SEEDS, VARIANTS, eligible)
    update_figures(combined, search, paper)
    bundle = out/'paper_results.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paper.iterdir()):
            if path.is_file():
                archive.write(path, path.name)
    print('Results for the article', bundle, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api="blas"):
        main()
