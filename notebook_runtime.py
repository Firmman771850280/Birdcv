"""Prepare a compatible worker without changing the notebook kernel environment."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SUPPORTED_MINORS = range(10, 14)
PROBE = """
import importlib, importlib.metadata as metadata, json
result = {"versions": {}, "errors": {}, "torch": {"ok": False, "cuda": False}}
for package, (module, expected) in PACKAGES.items():
    try:
        imported = importlib.import_module(module)
        version = metadata.version(package)
        if package == "opencv-python":
            version = getattr(imported, "__version__", "")
            expected = ".".join(expected.split(".")[:3])
        result["versions"][package] = version
        if version != expected:
            result["errors"][package] = "Expected " + expected
    except Exception as error:
        result["errors"][package] = str(error)
try:
    import numpy as np, torch
    from torchvision.ops import nms
    boxes = torch.from_numpy(np.array([[0, 0, 2, 2], [0, 0, 2, 2]], dtype=np.float32))
    scores = torch.tensor([0.9, 0.8])
    assert nms(boxes, scores, 0.5).tolist() == [0]
    result["torch"].update(ok=True, version=str(torch.__version__))
    if torch.cuda.is_available():
        try:
            assert nms(boxes.cuda(), scores.cuda(), 0.5).cpu().tolist() == [0]
            result["torch"]["cuda"] = True
        except Exception as error:
            result["torch"]["cuda_error"] = str(error)
except Exception as error:
    result["torch"]["error"] = str(error)
print("BIRDCV_PROBE=" + json.dumps(result))
"""


def prepare_worker(work, prefer_gpu):
    """Return a compatible Python executable, subprocess environment and inference device."""
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    log = work / "setup.log"
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PIP_USER="false",
        PIP_REQUIRE_VIRTUALENV="true",
        PIP_CONFIG_FILE=os.devnull,
        PIP_NO_INPUT="1",
        MPLBACKEND="Agg",
        YOLO_AUTOINSTALL="false",
        YOLO_OFFLINE="true",
    )
    for key, folder in {
        "XDG_CACHE_HOME": "cache",
        "PIP_CACHE_DIR": "pip",
        "TORCH_HOME": "torch",
        "UV_CACHE_DIR": "uv",
        "UV_PYTHON_INSTALL_DIR": "python",
        "UV_PYTHON_BIN_DIR": "uv-bin",
        "YOLO_CONFIG_DIR": "ultralytics",
        "MPLCONFIGDIR": "matplotlib",
    }.items():
        directory = work / folder
        directory.mkdir(parents=True, exist_ok=True)
        env[key] = str(directory)
    if not prefer_gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    executable_rel = "Scripts/python.exe" if os.name == "nt" else "bin/python"

    def run(args, check=True):
        args = list(map(str, args))
        result = subprocess.run(
            args,
            cwd=work,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
        )
        with log.open("a", encoding="utf-8") as output:
            output.write("\n$ " + json.dumps(args) + "\n" + result.stdout)
        if check and result.returncode:
            raise RuntimeError(
                f"Worker setup failed. See setup.log in the BirdCV work directory.\n{result.stdout[-2400:]}"
            )
        return result

    interpreter = os.environ.get("BIRDCV_PYTHON")
    use_kernel = (
        not interpreter
        and sys.version_info.major == 3
        and sys.version_info.minor in SUPPORTED_MINORS
    )
    if use_kernel:
        interpreter = sys.executable
    elif not interpreter:
        # Use an installed compatible interpreter, or bootstrap a private one.
        print(
            f"Python {sys.version_info.major}.{sys.version_info.minor} kernel: preparing a Python 3.13 worker."
        )
        uv = shutil.which("uv")
        if not uv:
            env_dir = work / "uv-bootstrap"
            uv = env_dir / ("Scripts/uv.exe" if os.name == "nt" else "bin/uv")
            if not uv.is_file():
                run([sys.executable, "-m", "venv", env_dir])
                run(
                    [
                        env_dir / executable_rel,
                        "-m",
                        "pip",
                        "install",
                        "--only-binary=:all:",
                        "uv==0.11.33",
                    ]
                )
        cmd = [uv, "--no-config", "python"]
        found = run([*cmd, "find", "--no-project", "--no-python-downloads", "3.13"], check=False)
        if found.returncode:
            run([*cmd, "install", "3.13", "--no-bin"])
            found = run([*cmd, "find", "--no-project", "--no-python-downloads", "3.13"])
        interpreter = found.stdout.splitlines()[-1].strip()

    version = run(
        [
            interpreter,
            "-c",
            "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')",
        ]
    )
    major, minor = map(int, version.stdout.splitlines()[-1].split("."))
    if major != 3 or minor not in SUPPORTED_MINORS:
        raise RuntimeError("BIRDCV_PYTHON must point to Python 3.10–3.13.")
    interpreter_id = hashlib.sha256(os.fsencode(Path(interpreter).resolve())).hexdigest()[:10]
    venv = work / f"venv-py{major}{minor}-{interpreter_id}"
    worker = venv / executable_rel
    if not worker.is_file():
        run([interpreter, "-m", "venv", "--without-pip", "--system-site-packages", venv])
    identity = run(
        [
            worker,
            "-c",
            "import sys,sysconfig,json; print(json.dumps([sys.prefix,sysconfig.get_path('purelib'),"
            "list(sys.version_info[:2])]))",
        ]
    )
    prefix, site, worker_version = json.loads(identity.stdout.splitlines()[-1])
    site = Path(site).resolve()
    if (
        Path(prefix).resolve() != venv
        or not site.is_relative_to(venv)
        or worker_version != [major, minor]
    ):
        raise RuntimeError(
            "The existing worker points to a different Python. Use a fresh BIRDCV_WORK_DIR."
        )
    # Reuse compatible site packages from the current Jupyter environment when possible.
    host_sites = [
        str(Path(p).resolve())
        for p in sys.path
        if use_kernel
        and p
        and Path(p).is_dir()
        and Path(p).name in ("site-packages", "dist-packages")
        and not Path(p).resolve().is_relative_to(venv)
    ]
    (site / "00_birdcv_host_packages.pth").write_text(
        "import sys; sys.path.extend(p for p in "
        + json.dumps(host_sites)
        + " if p not in sys.path)\n",
        encoding="ascii",
    )
    packages = {
        "numpy": ("numpy", "2.2.6" if minor >= 13 else "1.26.4"),
        "opencv-python": ("cv2", "4.12.0.88" if minor >= 13 else "4.11.0.86"),
        "scikit-learn": ("sklearn", "1.7.2"),
        "matplotlib": ("matplotlib", "3.10.6"),
        "Pillow": ("PIL", "12.0.0"),
        "pandas": ("pandas", "2.3.3"),
        "PyYAML": ("yaml", "6.0.3"),
        "ultralytics": ("ultralytics", "8.4.199"),
    }

    def probe():
        result = run([worker, "-c", "PACKAGES = " + repr(packages) + "\n" + PROBE], check=False)
        lines = [
            line.partition("=")[2]
            for line in result.stdout.splitlines()
            if line.startswith("BIRDCV_PROBE=")
        ]
        if lines:
            return json.loads(lines[-1])
        return {"errors": {"probe": result.stdout[-1400:]}, "torch": {"ok": False, "cuda": False}}

    if run([worker, "-m", "pip", "--version"], check=False).returncode:
        run([worker, "-m", "ensurepip", "--upgrade"])
    pip = [
        worker,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--progress-bar",
        "off",
        "--only-binary=:all:",
    ]
    numpy_version = packages["numpy"][1]
    # Preload the ABI-compatible NumPy before checking the host's Torch installation.
    numpy_check = (
        "import importlib.util,importlib.metadata,sys; from pathlib import Path; "
        f"assert importlib.metadata.version('numpy') == {numpy_version!r}; "
        "assert Path(importlib.util.find_spec('numpy').origin).resolve().is_relative_to(Path(sys.prefix).resolve())"
    )
    if run([worker, "-c", numpy_check], check=False).returncode:
        run([*pip, "--ignore-installed", "--no-deps", f"numpy=={numpy_version}"])
    status = probe()
    if not status["torch"]["ok"]:
        print("Installing CPU Torch and Torchvision.")
        index = (
            []
            if sys.platform == "darwin"
            else ["--index-url", "https://download.pytorch.org/whl/cpu"]
        )
        run([*pip, "--force-reinstall", *index, "torch==2.6.0", "torchvision==0.21.0"])
    if status["errors"] or not status["torch"]["ok"]:
        print("Installing the project dependencies.")
        run([*pip, *(f"{name}=={version}" for name, (_, version) in packages.items())])
        status = probe()
    if sys.platform.startswith("linux") and any(
        lib in str(status["errors"]) for lib in ("libGL", "libgthread", "libX")
    ):
        version = packages["opencv-python"][1]
        run([*pip, "--ignore-installed", "--no-deps", f"opencv-python-headless=={version}"])
        status = probe()
    if status["errors"] or not status["torch"]["ok"]:
        raise RuntimeError("Worker dependency check failed. See setup.log. " + json.dumps(status))
    device = "0" if prefer_gpu and status["torch"]["cuda"] else "cpu"
    print(f"Python {major}.{minor} worker ready. Device {'CUDA' if device == '0' else 'CPU'}.")
    return worker, env, device
