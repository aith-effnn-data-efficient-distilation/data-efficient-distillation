"""Build the pinned upstream fast_jl kernel in the selection environment only."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))


def patch_setup(source):
    original = "environ['TORCH_CUDA_ARCH_LIST']=\"7.0+PTX\""
    if source.count(original) != 1:
        raise ValueError('Unexpected upstream setup.py')
    return source.replace(original, "# Architecture supplied explicitly by the experiment configuration.")


def build(cfg, destination):
    import torch
    from torch.utils.cpp_extension import CUDA_HOME
    from experiment_io import dump, sha256
    started = time.monotonic()
    spec = cfg['cuda_build']
    destination = Path(destination); destination.mkdir(parents=True, exist_ok=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg['training']['visible_device']
    capability = '.'.join(map(str, torch.cuda.get_device_capability(0)))
    if capability != spec['arch']:
        raise ValueError('Configured architecture differs from actual GPU')
    if CUDA_HOME is None:
        raise RuntimeError('CUDA compiler toolkit unavailable')
    nvcc = subprocess.check_output([str(Path(CUDA_HOME)/'bin/nvcc'),'--version'], text=True, timeout=10)
    release = re.search(r'release (\d+)\.', nvcc)
    if not release or release.group(1) != torch.version.cuda.split('.')[0]:
        raise RuntimeError('CUDA compiler major differs from locked PyTorch CUDA')
    with urllib.request.urlopen(spec['url'], timeout=30) as response: archive = response.read()
    if hashlib.sha256(archive).hexdigest() != spec['sha256']:
        raise ValueError('fast_jl sdist SHA mismatch')
    # Extract only regular flat source files, never links or arbitrary paths.
    source = destination/'src'; source.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for entry in tar.getmembers():
            parts = Path(entry.name).parts
            if entry.isfile() and len(parts)==2 and parts[0]=='fast_jl-0.1.3':
                (source/parts[1]).write_bytes(tar.extractfile(entry).read())
    original = {p.name:sha256(p) for p in source.iterdir() if p.is_file()}
    setup = source/'setup.py'; setup.write_text(patch_setup(setup.read_text()))
    identity = dict(spec=spec, torch=torch.__version__, torch_cuda=torch.version.cuda,
                    nvcc=nvcc, arch=capability, source_sha256=original, patched_setup_sha256=sha256(setup))
    dump(destination/'build.json',dict(status='building',identity=identity))
    env=dict(os.environ,TORCH_CUDA_ARCH_LIST=spec['arch'],MAX_JOBS=str(spec['max_jobs']))
    # Parent owns the process-group watchdog; this child inherits that group.
    subprocess.run([sys.executable,'setup.py','build_ext','--inplace'],cwd=source,env=env,check=True)
    binaries=list(source.glob('fast_jl*.so'))
    if len(binaries)!=1:raise RuntimeError('Expected one fast_jl extension')
    report=dict(status='ok',identity=identity,binary_sha256=sha256(binaries[0]),
                extension_dir=str(source),build_s=time.monotonic()-started)
    dump(destination/'build.json',report)
    print('fast_jl build complete',flush=True)

if __name__=='__main__':
    build(json.loads(Path(sys.argv[1]).read_text()),Path(sys.argv[2]))
