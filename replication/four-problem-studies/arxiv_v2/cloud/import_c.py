"""Import or verify a complete Colab C certification, without rerunning the timed trials."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from shutil import copyfile
from statistics import median
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/scaling'))
from full_certify import RULE, protocol_key, summarize, write_atomic
from full_report import collect_inputs, full_names, require, score_gauss
from interpret import interpret
from train import PROTOCOL
from baseline import ARCHIVES


INPUT = ROOT / 'cloud/colab/c-certification-input.zip'
MARKER = 'cloud-C-import.json'
MANIFEST = 'colab-c-run.json'
EVIDENCE = 'cloud-C-evidence'
TRANSPORT = 'c-certification-results.zip'
LAYOUT = ('scaling', 'scaling-analysis', EVIDENCE)


def digest(path):
    with path.open('rb') as stream:
        import hashlib
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def member_names(jobs):
    trials = {f'scaling/{j}/{m}.json' for j in jobs for m in RULE['methods']}
    files = trials | {f'scaling-analysis/per_weight/{j}.json' for j in jobs} | {
        'scaling/summary.json', 'scaling/verified-receipt-hashes.json', 'scaling-analysis/full_report.json'}
    return trials, files


def unique_members(archive):
    names = archive.namelist()
    require(len(names) == len(set(names)), 'Duplicate ZIP member')
    return set(names)


def verify_dispatch(archive_path, run, jobs):
    with ZipFile(archive_path) as archive:
        names = unique_members(archive)
        m = json.loads(archive.read('input-manifest.json'))
        require(m['schema'] == 'colab-c-input/1' and m['jobs'] == jobs and m['protocol_key'] == protocol_key(),
                'Input dispatch roster or code differs')
        code = {'baseline.py', 'hardware.py', 'cloud/c_runner.py'} | {'experiments/scaling/' + s for s in
                ('train.py', 'protocol.json', 'full_certification_protocol.json', 'full_certify.py',
                 'full_report.py', 'deep_verified.py', 'interpret.py', 'diagnostics.py')}
        require(all(m['files'][rel] == digest(ROOT / rel) for rel in code) and
                all(m['files']['anc/' + name] == h for name, h in ARCHIVES.items()),
                'Dispatched verifier, diagnostics or baseline differ from the local registered versions')
        require(set(m['files']) | {'input-manifest.json'} == names and 'input-manifest.json' not in m['files'],
                'Input dispatch manifest is incomplete')
        # The dispatch zip is a local preregistered input artifact. Check its contents against
        # its manifest and bind the exact weight AND training-manifest bytes to this local run.
        for key, expected in m['files'].items():
            require(sha256(archive.read(key)).hexdigest() == expected, f'Dispatch member changed: {key}')
        sealed = json.loads(archive.read('run/assessment-inputs.json'))
        require(sealed['C'] == jobs, 'Archived input seal differs')
        for job, expected in jobs.items():
            local = run / 'C' / job
            for file in (job + '.json', 'manifest.json'):
                listed = m['files'][f'run/C/{job}/{file}']
                require(listed == digest(local / file), f'Local and dispatched inputs differ: {job}/{file}')
                if file != 'manifest.json':
                    require(listed == expected, f'Weight seal mismatch: {job}')
    return digest(archive_path)


def validate_manifest(m, input_hash, trials, files):
    require((m['schema'], m['provider'], m['input_zip_sha256'], m['protocol_key']) ==
            ('colab-c-certification/1', 'Google Colab', input_hash, protocol_key()),
            'Cloud return is for another provider, dispatch, code or schema')
    require(m['verified_receipts'] == 456 and m['verified_weights'] == 228 and
            m['checks'] == ['fixed_mesh_replay', 'full_report', 'full_report_check'],
            'Completion of cloud replay or diagnostic checks is missing')
    require(set(m['files']) == files and set(m['session_by_receipt']) == trials and
            all(isinstance(session, str) and re.fullmatch(r'[0-9a-f]{16}', session)
                for session in m['session_by_receipt'].values()),
            'Missing output or verification-session identity')
    from c_runner import cpu_signature
    signature = cpu_signature(m['hardware'])
    require(m['hardware']['device_used'] == 'cpu' and str(signature['os']).startswith('Linux') and
            bool(signature['cpu']['model']) and bool(signature['numpy']) and
            signature['thread_environment'] == {k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')} and
            signature == m['cpu_signature'] and
            sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest() == m['cpu_fingerprint'],
            'Cloud CPU identity is missing or inconsistent')


def unpack(path, stage, input_hash, trials, files):
    with ZipFile(path) as archive:
        require(unique_members(archive) == files | {MANIFEST}, 'Unexpected, missing or duplicate return ZIP member')
        m = json.loads(archive.read(MANIFEST))
        validate_manifest(m, input_hash, trials, files)
        for key in sorted(files | {MANIFEST}):
            content = archive.read(key)
            if key != MANIFEST:
                require(sha256(content).hexdigest() == m['files'][key], f'Transport hash differs: {key}')
            target = stage / EVIDENCE / MANIFEST if key == MANIFEST else stage / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)


def check_hardware(hardware, m, stage):
    from c_runner import cpu_signature
    require(hardware['device_used'] == 'cpu' and hardware['stage'] == stage and
            cpu_signature(hardware) == m['cpu_signature'], f'CPU signature or stage differs for {stage}')


def check_diagnostics(data, paths, m, report):
    observations = defaultdict(list)
    gauss = {}
    for job in sorted(paths):
        trial = read(data / 'scaling' / job / 'widths.json')
        diag = read(data / 'scaling-analysis/per_weight' / (job + '.json'))
        require(diag['grid'] == 17 and diag['field'] == trial['field'], f'Diagnostic input mismatch: {job}')
        check_hardware(diag['hardware'], m, 'C H1/H4 unit costs and derivative diagnostics')
        directions = diag['directions']
        require(len(directions) == 4 and {(d['material'], d['axis']) for d in directions} ==
                {(s, axis) for s in ('left', 'right') for axis in ('t', 'y')}, 'Missing directional diagnostic')
        for d in directions:
            require(Fraction(d['rigorous_derivative_div_factorial_upper']) >= 0, 'Negative derivative majorant')
            require(all(v is None or math.isfinite(v) and v >= 0 for v in (d['sampled_max'], d['upper_over_sampled'])),
                    'Invalid directional diagnostic')
        units = diag['unit_costs']
        times = (units['boxes_seconds'], units['panels_seconds'])
        require((units['rectangles'], units['nodes']) == (4, 144) and all(math.isfinite(t) and t > 0 for t in times),
                'Invalid diagnostic cost')
        shape = 'x'.join(map(str, diag['field']['hidden_widths']))
        observations[shape].append((times[0] / 4, times[1] / 144,
                                    *[d['upper_over_sampled'] for d in directions if d['upper_over_sampled'] is not None]))
        g = diag['float_gauss']
        require((g['order_per_axis'], g['material_panels'], g['node_evaluations_per_repeat']) == (16, 2, 512)
                and len(g['estimates']) == len(g['seconds']) == 3 and all(math.isfinite(v) for v in g['estimates'])
                and all(math.isfinite(t) and t > 0 for t in g['seconds']) and median(g['seconds']) == g['median_seconds']
                and g['position_vs_certified_interval'] == score_gauss(g['estimates'][1], trial['trace']['terminal']),
                'Invalid Gauss diagnostic')
        gauss[job] = dict(position=g['position_vs_certified_interval'], median_seconds=g['median_seconds'])
    groups = {}
    for shape, rows in observations.items():
        ratios = [x for row in rows for x in row[2:]]
        groups[shape] = dict(inputs=len(rows), median_seconds_per_box=median(r[0] for r in rows),
                             median_panel_seconds_per_node=median(r[1] for r in rows),
                             finite_diagnostic_ratios=len(ratios), median_upper_over_sampled=median(ratios) if ratios else None)
    require(report['unit_costs_and_directional_ratios'] == groups and report['diagnostic_points_per_material'] == 289,
            'Cost or derivative summary differs')
    require(report['float_gauss'] == dict(inputs=len(gauss), per_weight=gauss,
            median_per_job_seconds=median(r['median_seconds'] for r in gauss.values()),
            positions=dict(Counter(r['position'] for r in gauss.values()))), 'Gauss summary differs')


def audit(run, data, input_hash, jobs):
    trials, files = member_names(jobs)
    m = read(data / EVIDENCE / MANIFEST)
    validate_manifest(m, input_hash, trials, files)
    for key in files:
        require(digest(data / key) == m['files'][key], f'Received file changed: {key}')
    seal = read(data / 'scaling/verified-receipt-hashes.json')
    require(seal == {k.removeprefix('scaling/'): m['files'][k] for k in trials}, 'Cloud fixed-mesh replay seal differs')
    for key in trials:
        method = Path(key).stem
        check_hardware(read(data / key)['hardware'], m, f'C {method} verification')
    receipts = data / 'scaling'
    paths, training, widths = collect_inputs(run / 'C', receipts)
    summary = summarize(paths, receipts)
    report = read(data / 'scaling-analysis/full_report.json')
    require(read(receipts / 'summary.json') == summary == report['full_certification'] and
            summary['counts'] == {'widths': 228, 'absolute': 228}, 'Full certificate summary differs')
    devices = Counter((h['device'], h['gpu_model'] or h['cpu_model']) for h in training.values())
    require(report['training'] == training and report['training_protocol_sha256'] == digest(PROTOCOL) and
            report['certification_protocol_key'] == protocol_key() and report['training_hardware'] ==
            [dict(device=k[0], model=k[1], jobs=n) for k, n in sorted(devices.items())], 'Training provenance differs')
    for key, expected in interpret(widths).items():
        actual = report[key]
        require(len(actual) == len(expected), 'Missing regularization pairs or slopes')
        for a, b in zip(actual, expected, strict=True):
            require(set(a) == set(b) and all(a[k] == v or (isinstance(v, float) and isinstance(a[k], float) and
                    math.isclose(a[k], v, rel_tol=1e-12, abs_tol=1e-14)) for k, v in b.items()),
                    'Inconsistent scaling slope or matched-pair summary')
    check_diagnostics(data, paths, m, report)
    return dict(schema='local-colab-c-import/1', provider=m['provider'], input_zip_sha256=input_hash,
                protocol_key=protocol_key(), verified_weights=228, verified_receipts=456, verified_diagnostics=228,
                checks=m['checks'], cpu_fingerprint=m['cpu_fingerprint'], cpu_signature=m['cpu_signature'],
                cloud_manifest_sha256=digest(data / EVIDENCE / MANIFEST),
                transport_sha256=digest(data / EVIDENCE / TRANSPORT),
                replay_seal_sha256=digest(data / 'scaling/verified-receipt-hashes.json'),
                report_sha256=digest(data / 'scaling-analysis/full_report.json'))


@contextmanager
def import_lock(run):
    # OS-owned lock is released on process exit, even after an interrupted installation.
    with (run / '.cloud-C-import.lock').open('a+b') as lock:
        lock.seek(0)
        if sys.platform == 'win32':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def install(run, stage):
    # A prior interrupted install may have promoted one complete directory. A competing local
    # batch can never be merged into the cloud timings. Byte-identical directories are reusable.
    pending = []
    for key in LAYOUT:
        dest, src = run / key, stage / key
        if not dest.exists():
            pending.append((src, dest))
            continue
        require(dest.is_dir(), f'Conflicting existing path: {dest}')
        expected = {p.relative_to(src) for p in src.rglob('*') if p.is_file()}
        present = {p.relative_to(dest) for p in dest.rglob('*') if p.is_file()}
        require(expected == present and all(digest(src / f) == digest(dest / f) for f in expected),
                f'Existing local {key} differs; import stopped')
    for src, dest in pending:
        src.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('import', 'verify'))
    p.add_argument('archive', nargs='?', type=Path)
    p.add_argument('--input', type=Path, default=INPUT)
    p.add_argument('--sha256-file', type=Path, help='Verify the checksum downloaded from Drive (also auto-detected beside the ZIP)')
    p.add_argument('--run-root', type=Path, default=ROOT / 'full_run')
    args = p.parse_args()
    require((args.mode == 'import') == bool(args.archive), 'Supply one results ZIP for import only')
    require(args.archive or not args.sha256_file, 'The transport checksum is used at import')
    run = args.run_root.resolve()
    jobs = read(run / 'assessment-inputs.json')['C']
    require(set(jobs) == set(full_names()), 'Local input seal differs from the registered 228-job roster')
    input_hash = verify_dispatch(args.input, run, jobs)
    if args.mode == 'verify':
        if read(run / MARKER).get('schema') == 'local-colab-kaggle-c-import/1':
            from colab_replay_bridge import verify_installed
            verify_installed(run)
            print('Verified 456 original Colab online receipts, their Kaggle fixed-mesh replay seals and 228 diagnostics.')
            return
        require(audit(run, run, input_hash, jobs) == read(run / MARKER), 'Import marker differs')
    else:
        with import_lock(run), TemporaryDirectory(dir=run, prefix='.cloud-C-') as folder:
            stage = Path(folder)
            (stage / EVIDENCE).mkdir()
            incoming = stage / EVIDENCE / TRANSPORT
            copyfile(args.archive, incoming)
            sidecar = args.sha256_file or args.archive.with_name(TRANSPORT + '.sha256')
            if args.sha256_file or sidecar.exists():
                parts = sidecar.read_text(encoding='ascii').split()
                require(parts == [digest(incoming), TRANSPORT], 'Drive transport checksum differs')
            unpack(incoming, stage, input_hash, *member_names(jobs))
            record = audit(run, stage, input_hash, jobs)
            if (run / MARKER).exists():
                require(read(run / MARKER) == record, 'A different cloud batch is already installed')
            install(run, stage)
            write_atomic(run / MARKER, record)
    print('Verified input dispatch, 456 cloud-replayed CPU trials, 228 diagnostics and the full C report.')


if __name__ == '__main__':
    main()
