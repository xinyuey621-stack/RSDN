"""Stage timings, approximate host memory peaks, and experiment provenance.

CUDA memory values cover the PyTorch allocator only, not XGBoost or other CUDA
libraries. Host memory is sampled RSS summed over the process and its children;
short peaks may be missed and shared pages may be counted more than once.
"""
from contextlib import contextmanager
import hashlib
from importlib import metadata
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import threading
from time import perf_counter

try:
    import psutil
except ImportError:
    psutil = None


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


class _RSSSampler:
    def __init__(self, interval):
        self.interval = interval
        self.peak = None
        self.samples = 0
        self.errors = set()
        self.stop = threading.Event()
        self.thread = None
        self.process = None
        self.io_start = None
        self.io_end = None
        if psutil is not None:
            try:
                self.process = psutil.Process(os.getpid())
            except psutil.Error as error:
                self.errors.add(str(error))

    def sample(self):
        if self.process is None:
            return
        try:
            processes = [self.process] + self.process.children(recursive=True)
        except psutil.Error as error:
            self.errors.add(str(error))
            processes = [self.process]
        total, observed = 0, False
        for process in processes:
            try:
                total += process.memory_info().rss
                observed = True
            except psutil.NoSuchProcess:
                pass  # A child may exit between enumeration and sampling.
            except psutil.Error as error:
                self.errors.add(str(error))
        if observed:
            self.peak = total if self.peak is None else max(self.peak, total)
            self.samples += 1

    def _loop(self):
        while not self.stop.wait(self.interval):
            self.sample()

    def start(self):
        if self.process is not None:
            try:
                self.io_start = self.process.io_counters()._asdict()
            except (psutil.Error, AttributeError):
                pass
        self.sample()
        if self.process is not None:
            self.thread = threading.Thread(target=self._loop, daemon=True,
                                           name='rsdn-rss-sampler')
            self.thread.start()

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        self.sample()
        if self.process is not None:
            try:
                self.io_end = self.process.io_counters()._asdict()
            except (psutil.Error, AttributeError):
                pass


class _GPUSampler:
    """Sample the current process GPU usage, including CUDA context allocations.

    nvidia-smi is optional. This is sampled process usage, not an exact peak or
    whole-device usage; unrelated jobs are excluded. Sampling can miss spikes.
    """
    def __init__(self, enabled):
        self.enabled = enabled
        self.peak = None
        self.samples = 0
        self.error = None
        self.stop = threading.Event()
        self.thread = None

    def sample(self):
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                 '--format=csv,noheader,nounits'], capture_output=True,
                text=True, timeout=3, check=True)
            values = []
            for line in result.stdout.splitlines():
                fields = [field.strip() for field in line.split(',')]
                if len(fields) == 2 and fields[0] == str(os.getpid()):
                    values.append(int(fields[1]) * 2**20)
            if values:
                used = sum(values)
                self.peak = used if self.peak is None else max(self.peak, used)
                self.samples += 1
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            self.error = repr(error)

    def _loop(self):
        while not self.stop.is_set():
            self.sample()
            self.stop.wait(1.0)

    def start(self):
        if self.enabled:
            self.thread = threading.Thread(target=self._loop, daemon=True,
                                           name='rsdn-gpu-sampler')
            self.thread.start()

    def finish(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
            self.sample()


class RunMetrics:
    """Persist measurements after each stage, including failed stages.

    Pass a CUDA device explicitly to enable CUDA measurement. The profiler can
    also be used without PyTorch, CUDA, or psutil; unavailable values stay null.
    """
    def __init__(self, output, cuda_device=None, sample_interval=0.05,
                 stages=('loader', 'positional', 'pretrain', 'main', 'downstream')):
        if sample_interval <= 0:
            raise ValueError('sample_interval must be positive')
        self.output = Path(output)
        self.sample_interval = sample_interval
        self.cuda_device = cuda_device
        self.cuda = None
        if cuda_device is not None:
            try:
                import torch
                if torch.cuda.is_available():
                    self.cuda = torch.cuda
            except ImportError:
                pass
        self.start = perf_counter()
        self.profile = {
            'status': 'running', 'seconds': None, 'error': None,
            'cpu_memory_scope': 'sampled_process_tree_rss_sum_approximate',
            'cpu_memory_note': 'Short peaks may be missed; shared pages may be counted multiple times.',
            'cpu_sample_interval_seconds': sample_interval,
            'cuda_memory_scope': 'pytorch_allocator_only',
            'cuda_memory_note': 'Excludes XGBoost and other non-PyTorch CUDA allocations; peaks include allocations live at stage entry.',
            'gpu_process_scope': 'sampled_current_pid_all_devices_nvidia_smi',
            'gpu_process_note': '1 second sampling; may miss short peaks. Includes CUDA context. Null if unavailable.',
            'stages': {name: self._empty_stage() for name in stages},
        }
        self._save()

    @staticmethod
    def _empty_stage():
        return {'status': 'not_started', 'seconds': None, 'error': None,
                'cpu_rss_peak_bytes': None, 'cpu_rss_samples': 0,
                'cpu_sampling_errors': [], 'cuda_measurement_error': None,
                'cuda_peak_allocated_bytes': None, 'cuda_peak_reserved_bytes': None}

    def _save(self):
        _write_json(self.output / 'profile.json', self.profile)

    @contextmanager
    def stage(self, name, use_cuda=True):
        record = self._empty_stage()
        record['status'] = 'running'
        self.profile['stages'][name] = record
        cuda = self.cuda if use_cuda else None
        start = perf_counter()
        if cuda is not None:
            try:
                cuda.synchronize(self.cuda_device)
                cuda.reset_peak_memory_stats(self.cuda_device)
            except Exception as error:
                record['cuda_measurement_error'] = repr(error)
                record.update(status='failed', error=repr(error), seconds=perf_counter() - start)
                self._save()
                raise
        sampler = _RSSSampler(self.sample_interval)
        gpu_sampler = _GPUSampler(cuda is not None)
        sampler.start()
        gpu_sampler.start()
        start = perf_counter()
        self._save()
        try:
            yield record
        except BaseException as error:
            record['status'] = 'failed'
            record['error'] = repr(error)
            raise
        else:
            record['status'] = 'complete'
        finally:
            cuda_error = None
            if cuda is not None:
                try:
                    cuda.synchronize(self.cuda_device)
                    record['cuda_peak_allocated_bytes'] = int(cuda.max_memory_allocated(self.cuda_device))
                    record['cuda_peak_reserved_bytes'] = int(cuda.max_memory_reserved(self.cuda_device))
                except Exception as error:
                    record['cuda_measurement_error'] = repr(error)
                    if record['status'] != 'failed':
                        record.update(status='failed', error=repr(error))
                        cuda_error = error
            record['seconds'] = perf_counter() - start
            sampler.finish()
            gpu_sampler.finish()
            record['cpu_rss_peak_bytes'] = sampler.peak
            record['cpu_rss_samples'] = sampler.samples
            record['cpu_sampling_errors'] = sorted(sampler.errors)
            record['gpu_process_peak_bytes'] = gpu_sampler.peak
            record['gpu_process_samples'] = gpu_sampler.samples
            record['gpu_sampling_error'] = gpu_sampler.error
            record['process_io_bytes'] = ({key: sampler.io_end[key] - sampler.io_start[key]
                                          for key in ('read_bytes', 'write_bytes')}
                                         if sampler.io_start and sampler.io_end else None)
            self._save()
            if cuda_error is not None:
                raise cuda_error

    def finish(self, status='complete', error=None):
        self.profile['status'] = status
        self.profile['error'] = repr(error) if error is not None else None
        self.profile['seconds'] = perf_counter() - self.start
        self._save()


def write_provenance(output, root, embeddings, sources, cuda_device=None, source_hashes=None):
    """Record the installed environment, code, and completed embedding artifact."""
    import numpy as np
    packages = {}
    for package in ('torch', 'ogb', 'numpy', 'scipy', 'psutil'):
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    root = Path(root)
    current_hashes = {str(path): hashlib.sha256((root / path).read_bytes()).hexdigest()
                      for path in sources}
    import torch
    result = {
        'packages': packages,
        'source_sha256': source_hashes if source_hashes is not None else current_hashes,
        'source_changed_during_run': source_hashes is not None and source_hashes != current_hashes,
        'python': sys.version, 'python_executable': sys.executable,
        'platform': platform.platform(), 'logical_cpus': os.cpu_count(),
        'physical_memory_bytes': psutil.virtual_memory().total if psutil is not None else None,
        'torch_num_threads': torch.get_num_threads(), 'torch_cuda_build': torch.version.cuda,
        'torch_version': torch.__version__, 'recorded_utc': datetime.now(timezone.utc).isoformat(),
        'embedding_shape': list(embeddings.shape),
        'embedding_finite': all(bool(np.isfinite(embeddings[start:start + 65536]).all())
                                for start in range(0, len(embeddings), 65536)),
        'gpu': None, 'gpu_index': None,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'gpu_index_scope': 'logical_index_within_cuda_visible_devices',
    }
    if cuda_device is not None:
        import torch
        if torch.cuda.is_available():
            index = torch.device(cuda_device).index
            index = torch.cuda.current_device() if index is None else index
            result['gpu'] = torch.cuda.get_device_name(index)
            result['gpu_index'] = index
    with (Path(output) / 'provenance.json').open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)
    return result
