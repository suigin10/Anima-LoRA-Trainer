"""Build a fresh, isolated backend; publish paths only after verification."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
from zipfile import ZipFile

from .core import atomic_json, defaults, probe, probe_errors

TORCH_PROFILES = {
    'cu128': ('2.8.0', '0.23.0'),
    'cu124': ('2.6.0', '0.21.0'),
}

SD_SCRIPTS_COMMIT = '88ff6b5391e89822d0463df8769591273d0d28b1'
# Installations still carrying this previous bundled pin are migrated to
# SD_SCRIPTS_COMMIT automatically (it predates Anima 2.9B support in
# sd-scripts). A commit the user set themselves is never overwritten.
PREVIOUS_SD_SCRIPTS_COMMIT = 'cb70b96858477e716a2096292ab8aab433277f38'

# Match the upstream triton-windows PyTorch compatibility table, not latest.
TRITON_VERSIONS = {'2.6': '3.2', '2.8': '3.4', '2.13': '3.7'}
XFORMERS_VERSIONS = {'cu128': '0.0.32.post2', 'cu124': '0.0.29.post3'}


def install_triton(python, torch_version, cwd):
    minor = '.'.join(torch_version.split('.')[:2])
    version = TRITON_VERSIONS[minor]
    major, patch = map(int, version.split('.'))
    package = 'triton-windows' if os.name == 'nt' else 'triton'
    run([python, '-m', 'pip', 'install', '--only-binary=:all:',
         f'{package}>={version},<{major}.{patch + 1}'], cwd=cwd)
    # Import success alone does not prove the JIT/compiler/GPU works.
    run([python, str(Path(__file__).with_name('triton_check.py'))], cwd=cwd)



def validate_attention_options(backend, xformers=False, flash_wheel=''):
    if backend != 'sd-scripts' and (xformers or flash_wheel):
        raise ValueError('Optional xFormers / Flash Attention installation is for sd-scripts only')
    if flash_wheel:
        wheel = Path(flash_wheel).expanduser().resolve()
        if not wheel.is_file() or wheel.suffix.lower() != '.whl' or not wheel.name.lower().startswith('flash_attn-'):
            raise ValueError('Select an existing flash_attn-*.whl matching Python, PyTorch, CUDA and GPU')
        return str(wheel)
    return ''


def install_attention(python, profile, source, constraints, xformers=False, flash_wheel=''):
    # Install only binary extensions; never replace the pinned torch dependency.
    if xformers:
        run([python, '-m', 'pip', 'install', '--no-deps', '--only-binary=:all:', '-c', constraints,
             'xformers==' + XFORMERS_VERSIONS[profile], '--index-url',
             'https://download.pytorch.org/whl/' + profile], cwd=source)
        run([python, str(Path(__file__).with_name('attention_check.py')), 'xformers'], cwd=source)
    if flash_wheel:
        run([python, '-m', 'pip', 'install', '--no-deps', '--only-binary=:all:', '-c', constraints, flash_wheel], cwd=source)
        run([python, str(Path(__file__).with_name('attention_check.py')), 'flash'], cwd=source)


def register_environment(data_dir, additions):
    path = Path(data_dir) / 'environment.json'
    previous = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    env = {**previous, **additions}
    atomic_json(path, env)
    return env


def run(argv, cwd=None):
    print('\n> ' + subprocess.list2cmdline([str(x) for x in argv]), flush=True)
    environment = dict(os.environ, PYTHONNOUSERSITE='1', PIP_CONFIG_FILE=os.devnull)
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
        environment.pop(key, None)
    subprocess.run([str(x) for x in argv], cwd=cwd, env=environment, check=True)


def resolve_base_python(explicit=None):
    candidates = [[explicit]] if explicit else []
    if not explicit:
        if shutil.which('py'):
            candidates.extend([['py', '-3.12'], ['py', '-3.11']])
        candidates.append([sys.executable])
    for prefix in candidates:
        try:
            flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
            result = subprocess.run(prefix + ['-c', 'import sys,json,struct; print(json.dumps([sys.executable,list(sys.version_info[:2]),struct.calcsize("P")*8]))'],
                                    capture_output=True, text=True, timeout=15, creationflags=flags)
            if result.returncode == 0:
                path, version, bits = json.loads(result.stdout.strip())
                if version in ([3, 11], [3, 12]) and bits == 64:
                    return str(Path(path).resolve())
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    raise ValueError('64bit の Python 3.12 または 3.11 が必要です。Python 3.12 をインストールするか、作成用 Python を指定してください。')


def download(url, target):
    request = urllib.request.Request(url, headers={'User-Agent': 'Anima-LoRA-Trainer-Installer', 'Accept': 'application/vnd.github+json'})
    print('取得: ' + url, flush=True)
    target = Path(target)
    temporary = target.with_name(target.name + '.download')
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open('wb') as out:
        shutil.copyfileobj(response, out)
    os.replace(temporary, target)


def extract_source(archive, destination, required=('anima_train_network.py', 'requirements.txt')):
    destination = Path(destination).resolve()
    with ZipFile(archive) as bundle:
        # GitHub source archives have exactly one enclosing directory.
        roots = {item.filename.split('/')[0] for item in bundle.infolist() if item.filename}
        if len(roots) != 1:
            raise ValueError('取得した sd-scripts アーカイブの形式が不正です')
        for item in bundle.infolist():
            parts = item.filename.replace('\\', '/').split('/')[1:]
            if not parts or not any(parts):
                continue
            if any(part in ('.', '..') or ':' in part for part in parts):
                raise ValueError('アーカイブに不正なパスがあります')
            target = destination.joinpath(*parts).resolve()
            if not target.is_relative_to(destination):
                raise ValueError('アーカイブのパスが導入先を外れています')
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(item) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
    if not all((destination / name).is_file() for name in required):
        raise ValueError('取得した sd-scripts が Anima に対応していません')


@contextmanager
def installation_lock(folder):
    # OS locks are released even if the installer is forcibly stopped.
    with (Path(folder) / '.setup.lock').open('a+b') as lock:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise ValueError('同じ導入先で別のセットアップが実行中です')
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == 'nt':
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


def install(root, data_dir, base_python=None, profile='cu128', backend='sd-scripts', *, xformers=False, flash_wheel='', triton=False):
    if backend != 'sd-scripts':
        raise ValueError('Anima supports sd-scripts only')
    flash_wheel = validate_attention_options(backend, xformers, flash_wheel)
    folder = Path(root).resolve() / 'anima-env'
    marker = folder / '.anima-trainer.json'
    ownership = {'kind':'AnimaTrainerDedicatedBackend','schema_version':1}
    if folder.exists():
        if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8')) != ownership:
            raise ValueError('導入先はこのGUI専用の環境ではありません。別の導入先を指定してください。')
    else:
        folder.mkdir(parents=True,exist_ok=False)
        atomic_json(marker,ownership)
    with installation_lock(folder):
        return _install(folder,data_dir,base_python,profile,xformers=xformers,flash_wheel=flash_wheel,triton=triton)


def _install(folder, data_dir, base_python=None, profile='cu128', *, xformers=False, flash_wheel='', triton=False):
    if profile not in TORCH_PROFILES:
        raise ValueError('CUDA プロファイルが不正です')
    base = resolve_base_python(base_python)
    folder, data_dir = Path(folder).resolve(), Path(data_dir).resolve()
    record = {'status': 'installing', 'base_python': base, 'profile': profile, 'directory': str(folder), 'optional_attention': {'xformers': xformers, 'flash_wheel': flash_wheel, 'triton':triton}}
    try:
        print('専用環境: ' + str(folder), flush=True)
        print('[1/6] sd-scripts のソースを取得（Git のインストールは不要）', flush=True)
        commit_file = folder / 'upstream.json'
        if not commit_file.is_file():
            atomic_json(commit_file, {'sha': SD_SCRIPTS_COMMIT})
        commit = json.loads(commit_file.read_text(encoding='utf-8'))['sha']
        if commit == PREVIOUS_SD_SCRIPTS_COMMIT:
            print('sd-scripts を Anima 2.9B 対応の版へ更新します', flush=True)
            atomic_json(commit_file, {'sha': SD_SCRIPTS_COMMIT})
            commit = SD_SCRIPTS_COMMIT
            shutil.rmtree(folder / 'sd-scripts', ignore_errors=True)
            (folder / 'sd-scripts.zip').unlink(missing_ok=True)
        if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
            raise ValueError('GitHub の commit 情報が不正です')
        record['sd_scripts_commit'] = commit
        archive = folder / 'sd-scripts.zip'
        source = folder / 'sd-scripts'
        complete = source / '.anima-source-complete.json'
        if not complete.is_file() or not (source / 'anima_train_network.py').is_file() or not (source / 'requirements.txt').is_file():
            download(f'https://codeload.github.com/kohya-ss/sd-scripts/zip/{commit}', archive)
            extract_source(archive, source)
            atomic_json(complete, {'commit': commit})
        else:
            print('取得済み sd-scripts を確認しました。版を維持して利用します。', flush=True)

        python = folder / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        config_file = folder / 'venv' / 'pyvenv.cfg'
        if python.is_file() and config_file.is_file():
            print('[2/6] この GUI 専用の venv を確認・修復', flush=True)
        else:
            print('[2/6] 初回の専用 venv を新規作成', flush=True)
            run([base, '-m', 'venv', str(folder / 'venv')])
        # A base Python running inside another venv is still safe: venv does not copy its packages.
        run([python, '-m', 'ensurepip', '--upgrade'])
        run([python, '-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel'])

        print('[3/6] CUDA 版 PyTorch を導入', flush=True)
        torch_version, vision_version = TORCH_PROFILES[profile]
        run([python, '-m', 'pip', 'install', f'torch=={torch_version}', f'torchvision=={vision_version}',
             '--index-url', f'https://download.pytorch.org/whl/{profile}'])
        constraints = folder / 'torch-constraints.txt'
        constraints.write_text(f'torch=={torch_version}\ntorchvision=={vision_version}\n', encoding='utf-8')

        print('[4/6] sd-scripts と学習用パッケージを導入', flush=True)
        run([python, '-m', 'pip', 'install', '-c', constraints, '-r', 'requirements.txt'], cwd=source)
        run([python, '-m', 'pip', 'install', '-c', constraints, 'tensorboard', 'bitsandbytes', 'pytorch-optimizer==3.10.0', 'dadaptation==3.2'], cwd=source)
        if triton:
            install_triton(python, torch_version, source)
        install_attention(python, profile, source, constraints, xformers, flash_wheel)
        run([python, '-m', 'pip', 'check'], cwd=source)

        print('[5/6] CUDA / bf16 と Anima スクリプトを検証', flush=True)
        env = {'python': str(python), 'sd_scripts': str(source)}
        info = probe(env)
        settings = defaults()
        errors = probe_errors(info, settings)
        if errors:
            raise ValueError('\n'.join(errors) + '\nNVIDIA ドライバや CUDA プロファイルを確認してください。')
        run([python, 'anima_train_network.py', '--help'], cwd=source)
        with (folder / 'packages.txt').open('w', encoding='utf-8') as packages:
            subprocess.run([str(python), '-m', 'pip', 'freeze', '--all'], cwd=source, stdout=packages, check=True)

        print('[6/6] GUI に新しい環境を登録', flush=True)
        record.update(status='completed', environment=env, probe=info)
        atomic_json(folder / 'installation.json', record)
        atomic_json(data_dir / 'setup_options.json', {'root': str(folder.parent), 'profile': profile, 'backend': 'sd-scripts', 'base_python': base_python or '', 'xformers': xformers, 'flash_wheel': flash_wheel, 'triton':triton})
        # This is the commit point. Failures before here preserve the previous GUI configuration.
        env = register_environment(data_dir, env)
        print('導入完了。モデルと画像フォルダを選択すると学習を開始できます。', flush=True)
        return env
    except BaseException as exc:
        record.update(status='failed', error=str(exc))
        atomic_json(folder / 'installation.json', record)
        raise


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--data-dir', required=True)
    parser.add_argument('--base-python')
    parser.add_argument('--profile', choices=list(TORCH_PROFILES), default='cu128')
    parser.add_argument('--backend', choices=['sd-scripts'], default='sd-scripts')
    parser.add_argument('--triton', action='store_true', help='Install and test Triton for optional torch.compile')
    parser.add_argument('--xformers', action='store_true', help='Install a matching binary xFormers wheel (sd-scripts)')
    parser.add_argument('--flash-wheel', default='', help='Local compatible Flash Attention wheel (sd-scripts)')
    args = parser.parse_args()
    try:
        install(args.root, args.data_dir, args.base_python, args.profile, args.backend, xformers=args.xformers, flash_wheel=args.flash_wheel, triton=args.triton)
    except Exception as exc:
        print('\n導入に失敗しました: ' + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(1)

