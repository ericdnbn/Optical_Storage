"""Rune Studio local API — Phase 1: live optical target preparation.

Run from the caustics root:
    python -m uvicorn apps.api.main:app --reload --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from io import BytesIO
import hashlib
import json
import os
import signal
from pathlib import Path
import re
import shutil
import sys
from uuid import uuid4

from refinement_quality import enrich_refinement_report
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from PIL import Image, ImageOps, UnidentifiedImageError
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
PREPARE_SCRIPT = ROOT / "prepare_target.py"
DATA = ROOT / "apps" / "data" / "projects"
DATA.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ID_PATTERN = re.compile(r"[a-f0-9]{32}\Z")

app = FastAPI(title="Rune Studio API", version="0.5.0")
OPTIMIZER = ROOT / "build" / "optimize_image"
RAYTRACER = ROOT / "forward_raytrace_image.py"
REFINER = ROOT / "render_guided_refinement.py"
REFINEMENT_PYTHON = os.environ.get("RUNE_REFINEMENT_PYTHON", sys.executable)
BASELINE_RAYS = 10_000_000
ACTIVE_RUN: str | None = None
RUN_TASKS: set[asyncio.Task] = set()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    # Atomic updates so polling never reads a partially-written status.
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise HTTPException(404, "Record not found")
    return json.loads(path.read_text(encoding="utf-8"))


def rectangles_overlap(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


class TextReplacement(BaseModel):
    box: list[float] = Field(min_length=4, max_length=4)
    text: str = Field(min_length=1, max_length=160)
    text_color: Literal["dark", "bright", "auto"] = "dark"

    @model_validator(mode="after")
    def valid_box(self):
        from math import isfinite
        x0, y0, x1, y1 = self.box
        if not all(isfinite(t) for t in self.box) or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Text box must be normalized with increasing coordinates")
        if not self.text.strip():
            raise ValueError("Replacement text cannot be blank")
        return self




class PreprocessSettings(BaseModel):
    """Validated UI settings. Other CLI-only features remain available for later panels."""
    floor: float = Field(0.06, gt=0.0, le=1.0)
    width_mm: float = Field(63.5, gt=0.0, le=500.0)
    height_mm: float = Field(88.9, gt=0.0, le=500.0)
    fit: Literal["contain", "cover", "stretch"] = "contain"
    invert: bool = False
    auto_crop: bool = False
    brightness: float = Field(1.0, ge=0.5, le=2.0)
    contrast: float = Field(1.0, ge=0.5, le=2.5)
    gamma: float = Field(1.0, ge=0.5, le=2.5)
    tone_map: Literal["none", "autocontrast", "equalize"] = "none"
    sharpen: float = Field(0.0, ge=0.0, le=1.5)
    sharpen_radius_mm: float = Field(0.2, gt=0.0, le=3.0)
    line_art_preserve: bool = False
    line_art_strength: float = Field(0.5, ge=0.0, le=1.0)
    line_art_radius_mm: float = Field(1.0, gt=0.0, le=3.0)
    ink: Literal["dark", "bright"] = "dark"
    adaptive_stroke_mm: float | None = Field(None, gt=0.0, le=4.0)
    simplify_min_feature_mm: float | None = Field(None, gt=0.0, le=4.0)
    text_replacements: list[TextReplacement] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def no_overlapping_text(self):
        for i, region in enumerate(self.text_replacements):
            if any(rectangles_overlap(region.box, prev.box) for prev in self.text_replacements[:i]):
                raise ValueError("Selected text boxes overlap; select only one region per area")
        return self


class SaveTargetRequest(BaseModel):
    name: str = Field("Prepared target", min_length=1, max_length=100)
    settings: PreprocessSettings


class DetectRequest(BaseModel):
    settings: PreprocessSettings
    mode: Literal["ocr", "heuristic", "both"] = "both"
    language: str = Field("eng", min_length=2, max_length=20, pattern=r"^[a-zA-Z_+]+$")
    scale: int = Field(1, ge=1, le=3)


class RefineRequest(BaseModel):
    iterations: int = Field(160, ge=5, le=500)
    max_delta_um: float = Field(10.0, ge=0.25, le=30.0, allow_inf_nan=False)
    correction_mode: Literal['coarse', 'fine', 'full'] = 'fine'
    detector_pixels: Literal[128, 256, 512] = 256
    samples_per_face: Literal[4, 9, 16] = 9
    face_samples: int = Field(0, ge=0, le=1_000_000)  # 0 = every triangle
    edge_weight: float = Field(1.0, ge=0.0, le=10.0, allow_inf_nan=False)
    training_sigma: float = Field(0.0, ge=0.0, le=2.0, allow_inf_nan=False)
    learning_rate: float = Field(0.01, ge=1e-7, le=0.5, allow_inf_nan=False)
    early_stop_patience: int = Field(16, ge=1, le=100)
    min_height_step_um: float = Field(0.001, ge=0, le=1, allow_inf_nan=False)


class StartRunRequest(BaseModel):
    target_id: str
    columns: int = Field(128, ge=16, le=1024)
    rows: int = Field(176, ge=16, le=1024)
    rays: int = Field(10_000_000, ge=10_000_000, le=1_000_000_000)
    distance_m: float = Field(1.5, ge=0.25, le=10.0, allow_inf_nan=False)


class DiagnosticRequest(BaseModel):
    rays: int = Field(1_000_000, ge=10_000, le=1_000_000_000)
    smooth_px: float = Field(0.5, ge=0.0, le=5.0, allow_inf_nan=False)
    image_pixels: int = Field(512, ge=256, le=1024)



def project_directory(pid: str) -> Path:
    if not ID_PATTERN.fullmatch(pid):
        raise HTTPException(404, "Project not found")
    path = DATA / pid
    if not path.is_dir():
        raise HTTPException(404, "Project not found")
    return path


def item_id(value: str) -> str:
    if not ID_PATTERN.fullmatch(value):
        raise HTTPException(404, "Asset not found")
    return value


def cli_arguments(settings: PreprocessSettings) -> list[str]:
    """Allowlist CLI flags: no shell or arbitrary user-supplied arguments."""
    args = [
        "--size", "512", "--floor", str(settings.floor),
        "--width-mm", str(settings.width_mm),
        "--height-mm", str(settings.height_mm),
        "--fit", settings.fit, "--brightness", str(settings.brightness),
        "--contrast", str(settings.contrast), "--gamma", str(settings.gamma),
        "--tone-map", settings.tone_map, "--sharpen", str(settings.sharpen),
        "--sharpen-radius-mm", str(settings.sharpen_radius_mm),
        "--ink", settings.ink,
    ]
    if settings.invert:
        args.append("--invert")
    if settings.auto_crop:
        args.append("--auto-crop")
    if settings.line_art_preserve:
        args += [
            "--line-art-preserve", "--line-art-strength", str(settings.line_art_strength),
            "--line-art-radius-mm", str(settings.line_art_radius_mm),
        ]
    if settings.adaptive_stroke_mm is not None:
        args += ["--adaptive-stroke-mm", str(settings.adaptive_stroke_mm)]
    if settings.simplify_min_feature_mm is not None:
        args += ["--simplify-min-feature-mm", str(settings.simplify_min_feature_mm)]
    return args


async def generate_target(project: Path, target_dir: Path, settings: PreprocessSettings, extra: list[str] | None = None, timeout: int = 90):
    target_dir.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(PREPARE_SCRIPT), str(project / "original.png"),
               "--output", str(target_dir), *cli_arguments(settings)]
    if settings.text_replacements:
        regions = target_dir / "selected_text_regions.json"
        regions.write_text(json.dumps([r.model_dump() for r in settings.text_replacements],
                                      ensure_ascii=False), encoding="utf-8")
        command += ["--text-regions", str(regions)]
    command += extra or []
    try:
        proc = await asyncio.create_subprocess_exec(
            *command, cwd=str(ROOT),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            raise HTTPException(504, "Preprocessing timed out")
        if proc.returncode != 0:
            detail = (stderr or stdout).decode("utf-8", errors="replace")[-1500:]
            raise HTTPException(422, f"Preprocessing failed: {detail}")
        if not (target_dir / "target_preview.png").is_file():
            raise HTTPException(500, "Preprocessor did not create a preview")
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise


@app.get("/api/health")
def health():
    return {"status": "ok", "application": "Rune Studio", "version": "0.5.0"}


@app.post("/api/projects", status_code=201)
async def create_project(file: UploadFile = File(...)):
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds 12 MB")
    try:
        with Image.open(BytesIO(raw)) as opened:
            if opened.format not in ("PNG", "JPEG", "WEBP"):
                raise HTTPException(415, "Please upload PNG, JPEG, or WebP")
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise HTTPException(413, "Image exceeds 20 megapixels")
            image = ImageOps.exif_transpose(opened)
            image.load()
            image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(415, "Invalid image file")

    pid = uuid4().hex
    project = DATA / pid
    project.mkdir(parents=True)
    image.save(project / "original.png")
    (project / "project.json").write_text(json.dumps({
        "id": pid, "name": (file.filename or "Untitled")[:200],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2))
    return {"project_id": pid, "original_url": f"/api/projects/{pid}/original"}


@app.get("/api/projects/{pid}/original")
def original_image(pid: str):
    return FileResponse(project_directory(pid) / "original.png", media_type="image/png")


@app.post("/api/projects/{pid}/preview")
async def preview_target(pid: str, settings: PreprocessSettings):
    project = project_directory(pid)
    revision = uuid4().hex
    out = project / "previews" / revision
    await generate_target(project, out, settings)
    # Keep the most recent 12 revisions. Each preview has a unique URL.
    revisions = sorted((project / "previews").iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in revisions[12:]:
        if old.is_dir():
            shutil.rmtree(old, ignore_errors=True)
    return {"preview_url": f"/api/projects/{pid}/previews/{revision}"}


@app.get("/api/projects/{pid}/previews/{revision}")
def preview_image(pid: str, revision: str):
    path = project_directory(pid) / "previews" / item_id(revision) / "target_preview.png"
    if not path.is_file():
        raise HTTPException(404, "Preview not found")
    return FileResponse(path, media_type="image/png")


@app.post("/api/projects/{pid}/targets", status_code=201)
async def save_target(pid: str, data: SaveTargetRequest):
    project = project_directory(pid)
    tid = uuid4().hex
    out = project / "targets" / tid
    await generate_target(project, out, data.settings)
    (out / "target.json").write_text(json.dumps({
        "id": tid, "name": data.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": data.settings.model_dump(),
    }, indent=2))
    return {
        "target_id": tid,
        "preview_url": f"/api/projects/{pid}/targets/{tid}/preview",
        "density_url": f"/api/projects/{pid}/targets/{tid}/density",
    }


@app.get("/api/projects/{pid}/targets/{tid}/preview")
def saved_preview(pid: str, tid: str):
    path = project_directory(pid) / "targets" / item_id(tid) / "target_preview.png"
    if not path.is_file():
        raise HTTPException(404, "Target not found")
    return FileResponse(path, media_type="image/png")


@app.get("/api/projects/{pid}/targets/{tid}/density")
def saved_density(pid: str, tid: str):
    path = project_directory(pid) / "targets" / item_id(tid) / "density.txt"
    if not path.is_file():
        raise HTTPException(404, "Density not found")
    return FileResponse(path, media_type="text/plain", filename="density.txt")


# ---------------- Target and project history ----------------

@app.get("/api/projects")
def list_projects():
    projects = []
    for path in DATA.iterdir():
        if path.is_dir() and ID_PATTERN.fullmatch(path.name):
            info = path / "project.json"
            if info.is_file():
                data = read_json(info)
                projects.append({**data, "original_url": f"/api/projects/{path.name}/original"})
    return sorted(projects, key=lambda item: item.get("created_at", ""), reverse=True)


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    project = project_directory(pid)
    meta = read_json(project / "project.json")
    return {**meta, "project_id": pid, "original_url": f"/api/projects/{pid}/original"}


@app.get("/api/projects/{pid}/targets")
def list_targets(pid: str):
    project = project_directory(pid)
    output = []
    folder = project / "targets"
    if folder.exists():
        for target in folder.iterdir():
            if target.is_dir() and ID_PATTERN.fullmatch(target.name) and (target / "target.json").is_file():
                meta = read_json(target / "target.json")
                output.append({**meta, "target_id": target.name,
                    "preview_url": f"/api/projects/{pid}/targets/{target.name}/preview",
                    "density_url": f"/api/projects/{pid}/targets/{target.name}/density"})
    return sorted(output, key=lambda item: item.get("created_at", ""), reverse=True)


# ---------------- OCR detection: only runs on explicit user action ----------------

@app.post("/api/projects/{pid}/detect-text")
async def detect_text(pid: str, request: DetectRequest):
    project = project_directory(pid)
    scan_id = uuid4().hex
    output = project / "detections" / scan_id
    # Text is NOT changed in this pass. Do not feed saved replacement boxes into detection.
    settings = request.settings.model_copy(update={"text_replacements": []})
    extra = ["--text-regions", "auto", "--text-detect-mode", request.mode,
             "--ocr-lang", request.language, "--ocr-scale", str(request.scale),
             "--ocr-detect-confidence", "0", "--ocr-apply-confidence", "85"]
    await generate_target(project, output, settings, extra=extra, timeout=180)
    path = output / "text_candidates.json"
    if not path.exists():
        raise HTTPException(500, "Preprocessor did not produce text candidates. Check prepare_target.py version")
    raw = json.loads(path.read_text(encoding="utf-8"))
    candidates = []
    for idx, c in enumerate(raw[:300]):
        box = c.get("box", [])
        if len(box) != 4:
            continue
        candidates.append({"id": f"c{idx}", "box": box,
                           "text": str(c.get("text", "")),
                           "confidence": max(0.0, min(100.0, float(c.get("confidence", 0)))),
                           "source": c.get("source", "heuristic")})
    return {"scan_id": scan_id, "candidates": candidates,
            "preview_url": f"/api/projects/{pid}/previews/{scan_id}/detected"}


@app.get("/api/projects/{pid}/previews/{scan_id}/detected")
def detected_image(pid: str, scan_id: str):
    path = project_directory(pid) / "detections" / item_id(scan_id) / "target_preview.png"
    if not path.is_file():
        raise HTTPException(404, "Detection preview not found")
    return FileResponse(path, media_type="image/png")


# ---------------- Optimization jobs (one heavy local run at a time) ----------------

def run_directory(pid: str, rid: str) -> Path:
    path = project_directory(pid) / "runs" / item_id(rid)
    if not path.is_dir():
        raise HTTPException(404, "Run not found")
    return path


def recovered_run_status(path: Path) -> dict:
    status = read_json(path / "run.json")
    if status.get('projection_status') == 'rendering' and ACTIVE_RUN != status.get('id'):
        status['projection_status'] = 'failed'
        status['projection_error'] = 'API restarted during projection rendering; try again'
        status['updated_at'] = utc_now()
        write_json(path / 'run.json', status)
    if status.get("status") in ("running", "queued") and ACTIVE_RUN != status.get("id"):
        # A local API restart cannot resume its in-memory task.
        status["status"] = "interrupted"
        status["stage"] = "API restarted while job was active; rerun from the saved target"
        status["updated_at"] = utc_now()
        write_json(path / "run.json", status)
    return status


async def run_engine(command: list[str], status: dict, path: Path, stage: str, timeout: int):
    status["stage"] = stage
    status["updated_at"] = utc_now()
    write_json(path / "run.json", status)
    proc = await asyncio.create_subprocess_exec(
        *command, cwd=str(ROOT), stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    try:
        async def read_lines():
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                decoded = line.decode("utf-8", errors="replace")
                status["log"] = (status.get("log", "") + decoded)[-30_000:]
                if decoded.startswith("Surface pass "):
                    status["stage"] = "surface reconstruction — " + decoded.split(":", 1)[0].strip()
                status["updated_at"] = utc_now()
                write_json(path / "run.json", status)
        await asyncio.wait_for(read_lines(), timeout=timeout)
        rc = await asyncio.wait_for(proc.wait(), timeout=10)
        if rc != 0:
            raise RuntimeError(f"{stage} failed (exit {rc}); see log")
    except BaseException:
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=4)
            except asyncio.TimeoutError:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await proc.wait()
        raise



def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def raytrace_timeout(rays: int) -> int:
    """Allow unusually large render requests while retaining a time limit.

    This is a safety cutoff, not a performance prediction. A billion-ray
    run can still take a long time on a laptop.
    """
    return min(24 * 3600, max(3600, (rays * 3600 + 49_999_999) // 50_000_000))


async def produce_projection(pid: str, target_id: str, run_dir: Path, status: dict, rays: int):
    """Render from the *existing* run mesh and the run's saved target density.

    The optimizer is never rerun here. Existing Matplotlib comparison.png
    is retained for scientific/debug use; the new PNGs are clean rasters.
    """
    target_dir = DATA / pid / 'targets' / target_id
    density = target_dir / 'density.txt'
    preview = target_dir / 'target_preview.png'
    surface = run_dir / 'optimized_surface.obj'
    plate = run_dir / 'optimized_plate.obj'
    for item in (density, preview, surface, plate):
        if not item.is_file():
            raise RuntimeError(f'Missing required projection input: {item.name}')

    # Enforce target provenance across optimization and later re-renders.
    expected_hash = status.get('optimization_density_sha256')
    if expected_hash and sha256_file(density) != expected_hash:
        raise RuntimeError('Saved target density has changed since surface optimization')

    await run_engine([
        sys.executable, str(RAYTRACER),
        '--surface', str(surface), '--plate', str(plate),
        '--density', str(density), '--output', str(run_dir / 'comparison.png'),
        '--rays', str(rays), '--raw-output-dir', str(run_dir),
        '--image-pixels', '512', '--smooth-px', '0',
        '--exposure-smoothing-px', '1.5', '--distance', str(status.get('distance_m', 1.5)),
    ], status, run_dir, 'forward ray tracing', timeout=raytrace_timeout(rays))

    expected = ('comparison.png', 'projection.png', 'target_irradiance.png',
                'difference.png', 'metrics.json')
    for name in expected:
        if not (run_dir / name).is_file():
            raise RuntimeError(f'Ray tracer did not create {name}; check updated forward_raytrace_image.py')
    metrics = json.loads((run_dir / 'metrics.json').read_text(encoding='utf-8'))
    if (metrics.get('density_sha256') != sha256_file(density)
        or metrics.get('surface_obj_sha256') != sha256_file(surface)
        or metrics.get('plate_obj_sha256') != sha256_file(plate)
        or abs(float(metrics.get('projection_distance_m', 0)) - float(status.get('distance_m', 1.5))) > 1e-9):
        raise RuntimeError('Projection asset provenance check failed')
    if metrics.get('metric_smoothing_px') != 0 or metrics.get('rays') != rays:
        raise RuntimeError('Baseline projection did not use requested rays and zero smoothing')
    status['projection_status'] = 'ready'
    status['target_preview_sha256'] = sha256_file(preview)
    status['density_sha256'] = metrics['density_sha256']
    status['projection_surface_sha256'] = metrics['surface_obj_sha256']
    status['projection_rays'] = rays
    status['projection_error'] = None
    status['updated_at'] = utc_now()
    write_json(run_dir / 'run.json', status)


async def regenerate_projection(pid: str, rid: str):
    """Upgrade an older completed run without recomputing the glass surface."""
    global ACTIVE_RUN
    path = DATA / pid / 'runs' / rid
    status = read_json(path / 'run.json')
    try:
        await produce_projection(pid, status['target_id'], path, status, max(BASELINE_RAYS, int(status['rays'])))
    except asyncio.CancelledError:
        status['projection_status'] = 'failed'
        status['projection_error'] = 'Projection rendering cancelled'
        raise
    except Exception as exc:
        status['projection_status'] = 'failed'
        status['projection_error'] = str(exc)
    finally:
        status['stage'] = 'complete'
        status['updated_at'] = utc_now()
        write_json(path / 'run.json', status)
        if ACTIVE_RUN == rid:
            ACTIVE_RUN = None


async def execute_run(pid: str, rid: str, target_id: str, columns: int, rows: int, rays: int, distance_m: float):
    global ACTIVE_RUN
    path = DATA / pid / "runs" / rid
    meta_path = path / "run.json"
    status = read_json(meta_path)
    status["status"] = "running"
    write_json(meta_path, status)
    try:
        await run_engine([str(OPTIMIZER), str(DATA / pid / "targets" / target_id / "density.txt"),
                          str(path), str(columns), str(rows), str(distance_m)], status, path,
                         "optimal transport + surface optimization", timeout=7200)
        for name in ("optimized_surface.obj", "optimized_plate.obj", "optimized_plate.stl"):
            if not (path / name).is_file():
                raise RuntimeError(f"Optimization did not create {name}")
        await produce_projection(pid, target_id, path, status, max(BASELINE_RAYS, rays))
        status["status"] = "complete"
        status["stage"] = "complete"
    except asyncio.CancelledError:
        status["status"] = "cancelled"
        status["stage"] = "cancelled"
    except Exception as exc:
        status["status"] = "failed"
        status["stage"] = "failed"
        status["error"] = str(exc)
        status["projection_status"] = "failed"
        status["projection_error"] = str(exc)
    finally:
        status["updated_at"] = utc_now()
        write_json(meta_path, status)
        if ACTIVE_RUN == rid:
            ACTIVE_RUN = None


@app.post("/api/projects/{pid}/runs", status_code=202)
async def start_run(pid: str, request: StartRunRequest):
    global ACTIVE_RUN
    project = project_directory(pid)
    target_id = item_id(request.target_id)
    if not (project / "targets" / target_id / "density.txt").is_file():
        raise HTTPException(404, "Saved target not found")
    if ACTIVE_RUN is not None:
        raise HTTPException(409, "Another Rune Studio optimization is already running")
    if not OPTIMIZER.is_file():
        raise HTTPException(409, "Optimizer not built; run cmake --build build --target optimize_image -j2")
    if not RAYTRACER.is_file():
        raise HTTPException(409, "Missing forward_raytrace_image.py in caustics root")
    rid = uuid4().hex
    path = project / "runs" / rid
    path.mkdir(parents=True)
    write_json(path / "run.json", {"id": rid, "target_id": target_id,
        "status": "queued", "stage": "queued", "columns": request.columns,
        "rows": request.rows, "rays": request.rays, "distance_m": request.distance_m,
        "optimization_density_sha256": sha256_file(project / "targets" / target_id / "density.txt"),
        "projection_status": "pending",
        "created_at": utc_now(), "updated_at": utc_now(), "log": ""})
    ACTIVE_RUN = rid
    task = asyncio.create_task(execute_run(pid, rid, target_id, request.columns, request.rows, request.rays, request.distance_m))
    RUN_TASKS.add(task)
    task.add_done_callback(RUN_TASKS.discard)
    return {"run_id": rid, "status": "queued"}


@app.get("/api/projects/{pid}/runs")
def list_runs(pid: str):
    folder = project_directory(pid) / "runs"
    out = []
    if folder.exists():
        for path in folder.iterdir():
            if path.is_dir() and ID_PATTERN.fullmatch(path.name) and (path / "run.json").is_file():
                data = recovered_run_status(path)
                out.append({**data, "run_id": path.name, "log": data.get("log", "")[-1000:]})
    return sorted(out, key=lambda r: r.get("created_at", ""), reverse=True)


@app.get("/api/projects/{pid}/runs/{rid}")
def get_run(pid: str, rid: str):
    path = run_directory(pid, rid)
    return recovered_run_status(path)


@app.post("/api/projects/{pid}/runs/{rid}/cancel")
def cancel_run(pid: str, rid: str):
    path = run_directory(pid, rid)
    if ACTIVE_RUN != rid:
        raise HTTPException(409, "This run is not active")
    for task in list(RUN_TASKS):
        # A single active run is enforced for this local prototype.
        task.cancel()
    return {"cancel_requested": True}


@app.post("/api/projects/{pid}/runs/{rid}/render-projection", status_code=202)
async def render_existing_projection(pid: str, rid: str):
    """Re-render an older completed run's projection, without re-optimizing."""
    global ACTIVE_RUN
    path = run_directory(pid, rid)
    status = recovered_run_status(path)
    if status.get('status') != 'complete':
        raise HTTPException(409, 'Only completed surfaces can be re-rendered')
    if ACTIVE_RUN is not None:
        raise HTTPException(409, 'Another Rune Studio computation is running')
    if not RAYTRACER.is_file():
        raise HTTPException(409, 'Missing forward_raytrace_image.py')
    for name in ('optimized_surface.obj', 'optimized_plate.obj'):
        if not (path / name).is_file():
            raise HTTPException(404, f'Missing {name}')
    target_id = item_id(status['target_id'])
    if not (project_directory(pid) / 'targets' / target_id / 'density.txt').is_file():
        raise HTTPException(404, 'Saved target density no longer exists')
    status['projection_status'] = 'rendering'
    status['projection_error'] = None
    write_json(path / 'run.json', status)
    ACTIVE_RUN = rid
    task = asyncio.create_task(regenerate_projection(pid, rid))
    RUN_TASKS.add(task)
    task.add_done_callback(RUN_TASKS.discard)
    return {'run_id': rid, 'projection_status': 'rendering'}


@app.get("/api/projects/{pid}/runs/{rid}/assets/{filename}")
def run_asset(pid: str, rid: str, filename: str):
    allowed = {"comparison.png", "projection.png", "target_irradiance.png",
               "difference.png", "metrics.json", "optimized_surface.obj",
               "optimized_plate.obj", "optimized_plate.stl"}
    if filename not in allowed:
        raise HTTPException(404, "Asset not found")
    path = run_directory(pid, rid) / filename
    if not path.is_file():
        raise HTTPException(404, "Asset not ready")
    if filename.endswith('.png'):
        media = 'image/png'
    elif filename.endswith('.json'):
        media = 'application/json'
    else:
        media = 'application/octet-stream'
    inline = filename.endswith(('.png', '.json'))
    response = FileResponse(path, media_type=media, filename=None if inline else filename)
    if inline:
        # Assets may be regenerated in place for pre-Update-C runs.
        response.headers['Cache-Control'] = 'no-store'
    return response


# ---------------- Optical quality diagnostics ----------------
# Each diagnostic gets an immutable folder. It never writes the optimized mesh,
# the saved target, or the run's primary projection files.

def diagnostic_directory(pid: str, rid: str, did: str) -> Path:
    path = run_directory(pid, rid) / "diagnostics" / item_id(did)
    if not path.is_dir():
        raise HTTPException(404, "Diagnostic not found")
    return path


def diagnostic_status(path: Path) -> dict:
    meta = read_json(path / "diagnostic.json")
    if meta.get("status") in ("queued", "running") and ACTIVE_RUN != meta["id"]:
        meta["status"] = "interrupted"
        meta["error"] = "API restarted; rerender this diagnostic"
        meta["updated_at"] = utc_now()
        write_json(path / "diagnostic.json", meta)
    return meta


async def execute_diagnostic(pid: str, rid: str, did: str):
    global ACTIVE_RUN
    path = DATA / pid / "runs" / rid
    folder = path / "diagnostics" / did
    meta = read_json(folder / "diagnostic.json")
    run = read_json(path / "run.json")
    target_dir = DATA / pid / "targets" / item_id(run["target_id"])
    density = target_dir / "density.txt"
    surface = path / "optimized_surface.obj"
    plate = path / "optimized_plate.obj"
    proc = None
    try:
        for file in (density, surface, plate):
            if not file.is_file():
                raise RuntimeError(f"Missing diagnostic input: {file.name}")
        if run.get("optimization_density_sha256") and sha256_file(density) != run["optimization_density_sha256"]:
            raise RuntimeError("Target density changed since optimization")
        meta["status"] = "running"
        meta["updated_at"] = utc_now()
        write_json(folder / "diagnostic.json", meta)
        cmd = [sys.executable, str(RAYTRACER),
            "--surface", str(surface), "--plate", str(plate), "--density", str(density),
            "--output", str(folder / "comparison.png"),
            "--raw-output-dir", str(folder),
            "--rays", str(meta["rays"]), "--smooth-px", str(meta["smooth_px"]),
            "--image-pixels", str(meta["image_pixels"]),
            "--distance", str(run.get("distance_m", 1.5)), "--seed", "7",
            "--exposure-smoothing-px", "1.5"]
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)
        async def watch_progress():
            assert proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                message = line.decode("utf-8", errors="replace")
                meta["log"] = (meta.get("log", "") + message)[-5000:]
                found = re.search(r"Ray trace progress: .*?\((\d+(?:\.\d+)?)%\)", message)
                if found:
                    meta["progress_percent"] = float(found.group(1))
                    meta["updated_at"] = utc_now()
                    write_json(folder / "diagnostic.json", meta)
            return await proc.wait()

        try:
            result_code = await asyncio.wait_for(watch_progress(), timeout=raytrace_timeout(int(meta["rays"])))
        except asyncio.TimeoutError:
            if proc.returncode is None:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
            raise RuntimeError("Diagnostic ray tracing exceeded its configured time limit")
        if result_code != 0:
            raise RuntimeError(f"Ray tracing failed: {meta.get('log', '')[-1200:]}")
        metrics_file = folder / "metrics.json"
        for asset in ("projection.png", "target_irradiance.png", "difference.png", "metrics.json"):
            if not (folder / asset).is_file():
                raise RuntimeError(f"Missing diagnostic asset: {asset}")
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if (metrics.get("density_sha256") != sha256_file(density)
            or metrics.get("surface_obj_sha256") != sha256_file(surface)
            or metrics.get("plate_obj_sha256") != sha256_file(plate)
            or abs(float(metrics.get("projection_distance_m", 0)) - float(run.get("distance_m", 1.5))) > 1e-9):
            raise RuntimeError("Diagnostic provenance verification failed")
        meta["status"] = "ready"
        meta["progress_percent"] = 100.0
        meta["error"] = None
    except asyncio.CancelledError:
        if proc and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
        meta["status"] = "interrupted"
        meta["error"] = "Diagnostic was cancelled"
        raise
    except Exception as exc:
        meta["status"] = "failed"
        meta["error"] = str(exc)
    finally:
        meta["updated_at"] = utc_now()
        write_json(folder / "diagnostic.json", meta)
        if ACTIVE_RUN == did:
            ACTIVE_RUN = None


@app.post("/api/projects/{pid}/runs/{rid}/diagnostics", status_code=202)
async def start_diagnostic(pid: str, rid: str, request: DiagnosticRequest):
    global ACTIVE_RUN
    run_dir = run_directory(pid, rid)
    run = recovered_run_status(run_dir)
    if run.get("status") != "complete":
        raise HTTPException(409, "Complete surface optimization before running diagnostics")
    if ACTIVE_RUN is not None:
        raise HTTPException(409, "Another Rune Studio computation is active")
    if not RAYTRACER.is_file():
        raise HTTPException(409, "Missing forward_raytrace_image.py")
    did = uuid4().hex
    folder = run_dir / "diagnostics" / did
    folder.mkdir(parents=True)
    write_json(folder / "diagnostic.json", {
        "id": did, "status": "queued", "rays": request.rays,
        "smooth_px": request.smooth_px, "image_pixels": request.image_pixels,
        "distance_m": run.get("distance_m", 1.5),
        "seed": 7, "error": None, "progress_percent": 0.0,
        "created_at": utc_now(), "updated_at": utc_now(),
    })
    ACTIVE_RUN = did
    task = asyncio.create_task(execute_diagnostic(pid, rid, did))
    RUN_TASKS.add(task)
    task.add_done_callback(RUN_TASKS.discard)
    return {"diagnostic_id": did, "status": "queued"}


@app.post("/api/projects/{pid}/runs/{rid}/diagnostics/{did}/cancel")
def cancel_diagnostic(pid: str, rid: str, did: str):
    global ACTIVE_RUN
    diagnostic_directory(pid, rid, did)
    if ACTIVE_RUN != did:
        raise HTTPException(409, "This diagnostic is not active")
    for task in list(RUN_TASKS):
        task.cancel()
    return {"cancel_requested": True}


@app.get("/api/projects/{pid}/runs/{rid}/diagnostics")
def list_diagnostics(pid: str, rid: str):
    folder = run_directory(pid, rid) / "diagnostics"
    if not folder.exists():
        return []
    values = []
    for path in folder.iterdir():
        if path.is_dir() and ID_PATTERN.fullmatch(path.name) and (path / "diagnostic.json").is_file():
            values.append(diagnostic_status(path))
    return sorted(values, key=lambda item: item.get("created_at", ""), reverse=True)


@app.get("/api/projects/{pid}/runs/{rid}/diagnostics/{did}/assets/{filename}")
def diagnostic_asset(pid: str, rid: str, did: str, filename: str):
    if filename not in {"projection.png", "target_irradiance.png", "difference.png", "metrics.json"}:
        raise HTTPException(404, "Asset not available")
    path = diagnostic_directory(pid, rid, did) / filename
    if not path.is_file():
        raise HTTPException(404, "Diagnostic asset not ready")
    result = FileResponse(path, media_type="application/json" if filename.endswith(".json") else "image/png")
    result.headers["Cache-Control"] = "no-store"
    return result


# ---------------- Optional rendering-guided surface refinement ----------------
# Refined geometry is stored under each completed run, never overwriting
# optimized_surface.obj, optimized_plate.obj, or the run's baseline projection.

def refinement_directory(pid: str, rid: str) -> Path:
    return run_directory(pid, rid) / 'refinement'


def read_refinement_state(folder: Path) -> dict:
    job = folder / 'job.json'
    if not job.is_file():
        return {'status': 'not_started'}
    state = read_json(job)
    if state.get('status') in ('running', 'queued') and ACTIVE_RUN != state.get('job_id'):
        state['status'] = 'interrupted'
        state['error'] = 'The API restarted during refinement. Baseline geometry is unchanged.'
        state['updated_at'] = utc_now()
        write_json(job, state)
    if isinstance(state.get('report'), dict):
        state['report'] = enrich_refinement_report(state['report'])
    return state


async def execute_refinement(pid: str, rid: str, job_id: str, request: RefineRequest):
    global ACTIVE_RUN
    run = DATA / pid / 'runs' / rid
    folder = run / 'refinement'
    job = read_json(folder / 'job.json')
    meta = read_json(run / 'run.json')
    target_dir = DATA / pid / 'targets' / item_id(meta['target_id'])
    density = target_dir / 'density.txt'
    surface = run / 'optimized_surface.obj'
    plate = run / 'optimized_plate.obj'
    proc = None
    try:
        if meta.get('optimization_density_sha256') != sha256_file(density):
            raise RuntimeError('Saved density changed since the baseline optimization')
        if not REFINER.is_file():
            raise RuntimeError('Missing render_guided_refinement.py')
        # Never write into the original source asset directory.
        cmd = [REFINEMENT_PYTHON, str(REFINER), '--surface', str(surface),
            '--plate', str(plate), '--density', str(density),
            '--raytracer', str(RAYTRACER), '--output-dir', str(folder),
            '--columns', str(meta['columns']), '--rows', str(meta['rows']),
            '--distance', str(meta.get('distance_m', 1.5)),
            '--iterations', str(request.iterations),
            '--learning-rate', str(request.learning_rate),
            '--early-stop-patience', str(request.early_stop_patience),
            '--min-height-step-um', str(request.min_height_step_um),
            '--max-delta-um', str(request.max_delta_um),
            '--face-samples', str(request.face_samples),
            '--correction-mode', request.correction_mode,
            '--detector-pixels', str(request.detector_pixels),
            '--samples-per-face', str(request.samples_per_face),
            '--edge-weight', str(request.edge_weight),
            '--training-sigma', str(request.training_sigma),
            '--validation-levels', '1000000,5000000,10000000',
            '--validation-seeds', '7,19,31,43,59',
            '--publish-rays', str(BASELINE_RAYS)]
        job['status'] = 'running'
        job['updated_at'] = utc_now()
        write_json(folder / 'job.json', job)
        proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)

        async def collect():
            assert proc is not None and proc.stdout is not None
            while True:
                line = await proc.stdout.readline()
                if not line:
                    break
                msg = line.decode('utf-8', errors='replace')
                job['log'] = (job.get('log', '') + msg)[-10000:]
                match = re.search(r'Refinement step (\d+)/(\d+)', msg)
                if match:
                    job['progress_percent'] = 70.0 * int(match[1]) / max(1, int(match[2]))
                if msg.startswith('  detail '):
                    job['validation_pairs_done'] = min(7, job.get('validation_pairs_done', 0) + 1)
                    job['progress_percent'] = 70.0 + 3.5 * job['validation_pairs_done']
                if msg.startswith('Validated candidate:'):
                    job['progress_percent'] = 95.0
                job['updated_at'] = utc_now()
                write_json(folder / 'job.json', job)
            return await proc.wait()

        rc = await asyncio.wait_for(collect(), timeout=6 * 3600)
        if rc != 0:
            raise RuntimeError(f'Refinement process failed (code {rc}): {job.get("log", "")[-1300:]}')
        result = read_json(folder / 'refinement.json')
        expected = {'original_surface': sha256_file(surface),
                    'original_plate': sha256_file(plate), 'density': sha256_file(density)}
        if result.get('source_hashes') != expected:
            raise RuntimeError('Refinement source provenance check failed')
        job['accepted'] = bool(result['accepted'])
        job['report'] = result
        job['status'] = 'complete'
        job['progress_percent'] = 100.0
        job['error'] = None
    except asyncio.CancelledError:
        if proc is not None and proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            await proc.wait()
        job['status'] = 'cancelled'
        job['error'] = 'Refinement cancelled; original geometry unaffected'
        raise
    except Exception as exc:
        job['status'] = 'failed'
        job['error'] = str(exc)
    finally:
        job['updated_at'] = utc_now()
        write_json(folder / 'job.json', job)
        if ACTIVE_RUN == job_id:
            ACTIVE_RUN = None


@app.post('/api/projects/{pid}/runs/{rid}/refinement', status_code=202)
async def start_refinement(pid: str, rid: str, request: RefineRequest):
    global ACTIVE_RUN
    run = run_directory(pid, rid)
    meta = recovered_run_status(run)
    if meta.get('status') != 'complete':
        raise HTTPException(409, 'Finish the baseline surface optimization first')
    columns, rows = int(meta.get('columns', 0)), int(meta.get('rows', 0))
    if columns * rows > 400_000:
        raise HTTPException(422, 'Experimental refinement currently supports up to 400,000 surface vertices')
    face_count = 2 * (columns - 1) * (rows - 1)
    chosen_faces = min(face_count, request.face_samples) if request.face_samples else face_count
    if chosen_faces * request.samples_per_face > 3_000_000:
        raise HTTPException(422, 'Too many training ray samples for CPU refinement. Choose 4 samples per face or a smaller surface; the original mesh is unaffected.')
    if ACTIVE_RUN is not None:
        raise HTTPException(409, 'Another Rune Studio computation is active')
    if not REFINER.is_file():
        raise HTTPException(409, 'Missing rendering-guided refinement script')
    density = project_directory(pid) / 'targets' / item_id(meta['target_id']) / 'density.txt'
    if not density.is_file() or sha256_file(density) != meta.get('optimization_density_sha256'):
        raise HTTPException(409, 'Saved target density does not match the baseline run')
    for fname in ('optimized_surface.obj', 'optimized_plate.obj'):
        if not (run / fname).is_file():
            raise HTTPException(404, f'Missing baseline mesh: {fname}')
    folder = refinement_directory(pid, rid)
    if folder.exists() and (folder / 'job.json').is_file():
        previous = read_refinement_state(folder)
        if previous.get('status') in ('running', 'queued'):
            raise HTTPException(409, 'A refinement is already active for this surface')
        # Archive complete/rejected/failed attempts instead of forcing a
        # costly Ceres rerun or deleting experimental results. The latest
        # refinement remains at the existing stable API/Inspect path.
        history = run / 'refinement_history'
        history.mkdir(exist_ok=True)
        previous_id = previous.get('job_id') or uuid4().hex
        destination = history / previous_id
        if destination.exists():
            destination = history / (previous_id + '_' + uuid4().hex[:8])
        folder.rename(destination)
        # A preferred 'latest' points to this exact experiment, not whichever
        # experiment happens to become newest next.
        pref_file = run / 'preferred_variant.json'
        if pref_file.is_file() and read_json(pref_file).get('variant_id') == 'latest':
            write_json(pref_file, {'variant_id':destination.name, 'updated_at':utc_now()})
    folder.mkdir(parents=True, exist_ok=True)
    job_id = uuid4().hex
    write_json(folder / 'job.json', {'status': 'queued', 'job_id': job_id,
        'created_at': utc_now(), 'updated_at': utc_now(), 'log': '',
        'progress_percent': 0.0, 'accepted': False, 'error': None})
    ACTIVE_RUN = job_id
    task = asyncio.create_task(execute_refinement(pid, rid, job_id, request))
    RUN_TASKS.add(task)
    task.add_done_callback(RUN_TASKS.discard)
    return {'status': 'queued', 'job_id': job_id}


@app.get('/api/projects/{pid}/runs/{rid}/refinement')
def get_refinement(pid: str, rid: str):
    return read_refinement_state(refinement_directory(pid, rid))


@app.get('/api/projects/{pid}/runs/{rid}/refinement/assets/{filename}')
def refinement_asset(pid: str, rid: str, filename: str):
    # Only publish the accepted candidate, never an unvalidated trial.
    allowed = {'refined_surface.obj', 'refined_plate.obj', 'refined_plate.stl',
               'projection.png', 'difference.png', 'target_irradiance.png', 'metrics.json'}
    if filename not in allowed:
        raise HTTPException(404, 'Refinement asset not found')
    folder = refinement_directory(pid, rid)
    state = read_refinement_state(folder)
    if state.get('status') != 'complete' or not state.get('accepted'):
        raise HTTPException(409, 'No accepted refined surface is available')
    path = folder / ('final_render' if filename.endswith(('.png', '.json')) else '') / filename
    if not path.is_file():
        raise HTTPException(404, 'Refinement asset unavailable')
    media = 'image/png' if filename.endswith('.png') else ('application/json' if filename.endswith('.json') else 'application/octet-stream')
    return FileResponse(path, media_type=media, filename=None if filename.endswith(('.png', '.json')) else filename)


# ---------------- Update 3: independent, inspectable surface variants ----------------
# All historical folders were previously archived by job ID. The "latest"
# alias is resolved on every request, so old project data needs no migration.
VARIANT_GEOMETRY = {'refined_surface.obj', 'refined_plate.obj', 'refined_plate.stl'}
VARIANT_IMAGES = {'projection.png', 'target_irradiance.png', 'difference.png', 'metrics.json'}


def variant_folder(pid: str, rid: str, vid: str) -> Path:
    base = run_directory(pid, rid)
    if vid == 'latest':
        return base / 'refinement'
    # Archived names may have a duplicate-safe 8-hex suffix.
    if not re.fullmatch(r'[a-f0-9]{32}(?:_[a-f0-9]{8})?', vid):
        raise HTTPException(404, 'Refinement variant not found')
    folder = base / 'refinement_history' / vid
    if not folder.is_dir():
        raise HTTPException(404, 'Refinement variant not found')
    return folder


def candidate_render_path(folder: Path) -> Path | None:
    # Prefer the 10M clean baseline image. Earlier rejected results often have
    # only a saved 10M independent-validation image; never mislabel its count.
    for image_folder in (folder / 'inspect_render', folder / 'final_render'):
        if (image_folder / 'projection.png').is_file():
            return image_folder
    validation = folder / 'validation'
    if validation.is_dir():
        choices = []
        for image in validation.glob('*_seed*/candidate/projection.png'):
            match = re.fullmatch(r'(\d+)_seed(\d+)', image.parent.parent.name)
            if match:
                choices.append((int(match[1]), int(match[2]), image.parent))
        if choices:
            choices.sort(key=lambda x: (-x[0], x[1]))
            return choices[0][2]
    return None


def variant_summary(folder: Path, variant_id: str, is_latest: bool) -> dict:
    state = read_refinement_state(folder) if (folder / 'job.json').is_file() else {'status':'not_started'}
    report = state.get('report') if isinstance(state.get('report'), dict) else (
        enrich_refinement_report(read_json(folder / 'refinement.json')) if (folder / 'refinement.json').is_file() else None)
    has_mesh = all((folder / name).is_file() for name in VARIANT_GEOMETRY)
    image_folder = candidate_render_path(folder)
    render_state = read_json(folder / 'inspect_render_status.json') if (folder / 'inspect_render_status.json').is_file() else {'status': 'not_started'}
    return {'id':variant_id, 'is_latest':is_latest, 'created_at':state.get('created_at') or state.get('updated_at'),
            'status':state.get('status'), 'accepted_historical':bool(state.get('accepted')),
            'has_geometry':has_mesh, 'has_projection':image_folder is not None,
            'projection_rays':(read_json(image_folder / 'metrics.json').get('rays') if image_folder and (image_folder / 'metrics.json').is_file() else None),
            'render_status':render_state.get('status'), 'render_error':render_state.get('error'),
            'report':report}


@app.get('/api/projects/{pid}/runs/{rid}/variants')
def list_surface_variants(pid: str, rid: str):
    run = run_directory(pid, rid)
    pref_file = run / 'preferred_variant.json'
    preferred = read_json(pref_file).get('variant_id', 'original') if pref_file.is_file() else 'original'
    entries = []
    newest = run / 'refinement'
    if (newest / 'job.json').is_file():
        entries.append(variant_summary(newest, 'latest', True))
    history = run / 'refinement_history'
    if history.is_dir():
        for folder in history.iterdir():
            if folder.is_dir() and (folder / 'job.json').is_file() and re.fullmatch(r'[a-f0-9]{32}(?:_[a-f0-9]{8})?', folder.name):
                entries.append(variant_summary(folder, folder.name, False))
    # Assign chronological, per-optimization-run sequence numbers to ALL
    # recorded attempts (including those without completed mesh geometry).
    # Numbering does not depend on whether a variant is currently the "latest"
    # folder or has moved into refinement_history. The immutable ID remains the
    # actual API identifier; the number is a human-readable display ordinal.
    entries.sort(key=lambda x: (x.get('created_at') or '', x['id']))
    for number, entry in enumerate(entries, start=1):
        entry['refinement_number'] = number
    entries.reverse()  # Show newest first without changing their assigned numbers.
    available = {'original'} | {v['id'] for v in entries if v['has_geometry']}
    if preferred not in available:
        preferred = 'original'
    return {'preferred_variant':preferred, 'variants':entries}


class PreferredVariantRequest(BaseModel):
    variant_id: str


@app.post('/api/projects/{pid}/runs/{rid}/preferred-variant')
def set_preferred_variant(pid: str, rid: str, body: PreferredVariantRequest):
    run = run_directory(pid, rid)
    vid = body.variant_id
    if vid != 'original':
        folder = variant_folder(pid, rid, vid)
        if not all((folder / name).is_file() for name in VARIANT_GEOMETRY):
            raise HTTPException(409, 'This refinement has no complete candidate mesh')
    write_json(run / 'preferred_variant.json', {'variant_id':vid, 'updated_at':utc_now()})
    return {'preferred_variant':vid}


@app.get('/api/projects/{pid}/runs/{rid}/variants/{vid}/assets/{filename}')
def variant_asset(pid: str, rid: str, vid: str, filename: str):
    if filename not in VARIANT_GEOMETRY | VARIANT_IMAGES:
        raise HTTPException(404, 'Asset not found')
    folder = variant_folder(pid, rid, vid)
    if filename in VARIANT_GEOMETRY:
        path = folder / filename
    else:
        output = candidate_render_path(folder)
        path = output / filename if output is not None else folder / '_not_ready'
    if not path.is_file():
        raise HTTPException(404, 'Candidate asset not available')
    media = ('image/png' if filename.endswith('.png') else 'application/json' if filename.endswith('.json')
             else 'application/octet-stream')
    response = FileResponse(path, media_type=media,
                            filename=None if filename.endswith(('.png', '.json')) else filename)
    response.headers['Cache-Control'] = 'no-store'
    return response


async def render_variant(pid: str, rid: str, vid: str, rays: int):
    global ACTIVE_RUN
    folder = variant_folder(pid, rid, vid)
    state_path = folder / 'inspect_render_status.json'
    state = read_json(state_path)
    run = run_directory(pid, rid)
    meta = read_json(run / 'run.json')
    density = project_directory(pid) / 'targets' / item_id(meta['target_id']) / 'density.txt'
    proc = None
    try:
        if sha256_file(density) != meta.get('optimization_density_sha256'):
            raise RuntimeError('Target density does not match original surface')
        destination = folder / 'inspect_render'
        destination.mkdir(exist_ok=True)
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(RAYTRACER), '--surface', str(folder/'refined_surface.obj'),
            '--plate', str(folder/'refined_plate.obj'), '--density', str(density),
            '--output', str(destination/'comparison.png'), '--rays', str(rays),
            '--raw-output-dir', str(destination), '--image-pixels', '512', '--smooth-px','0',
            '--exposure-smoothing-px','1.5', '--distance',str(meta.get('distance_m',1.5)),
            cwd=str(ROOT), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=raytrace_timeout(rays))
        if proc.returncode != 0:
            raise RuntimeError((stdout or b'').decode(errors='replace')[-1800:] or 'Ray tracer failed')
        metrics = read_json(destination/'metrics.json')
        if (metrics.get('density_sha256') != sha256_file(density)
                or metrics.get('surface_obj_sha256') != sha256_file(folder/'refined_surface.obj')
                or metrics.get('plate_obj_sha256') != sha256_file(folder/'refined_plate.obj')
                or metrics.get('rays') != rays or metrics.get('metric_smoothing_px') != 0):
            raise RuntimeError('Candidate render provenance/settings mismatch')
        state.update(status='ready', error=None, updated_at=utc_now())
    except asyncio.CancelledError:
        if proc is not None and proc.returncode is None:
            try: os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError: pass
            await proc.wait()
        state.update(status='cancelled', error=None, updated_at=utc_now())
        raise
    except Exception as exc:
        state.update(status='failed', error=str(exc), updated_at=utc_now())
    finally:
        write_json(state_path,state)
        ACTIVE_RUN = None


@app.post('/api/projects/{pid}/runs/{rid}/variants/{vid}/render',status_code=202)
async def start_variant_render(pid: str, rid: str, vid: str):
    global ACTIVE_RUN
    folder=variant_folder(pid,rid,vid)
    if not all((folder / name).is_file() for name in VARIANT_GEOMETRY):
        raise HTTPException(409,'Candidate mesh not ready')
    if ACTIVE_RUN is not None:
        raise HTTPException(409,'Another Rune Studio computation is active')
    status_path=folder / 'inspect_render_status.json'
    old=read_json(status_path) if status_path.is_file() else {}
    if old.get('status')=='running':
        raise HTTPException(409,'Candidate projection render already running')
    write_json(status_path,{'status':'running','rays':BASELINE_RAYS,'updated_at':utc_now(),'error':None})
    ACTIVE_RUN=f'variant-render-{vid}'
    task=asyncio.create_task(render_variant(pid,rid,vid,BASELINE_RAYS))
    RUN_TASKS.add(task)
    task.add_done_callback(RUN_TASKS.discard)
    return {'status':'running','rays':BASELINE_RAYS}


@app.get('/api/projects/{pid}/runs/{rid}/variants/{vid}/render')
def get_variant_render(pid: str, rid: str, vid: str):
    folder=variant_folder(pid,rid,vid)
    status_path=folder / 'inspect_render_status.json'
    return read_json(status_path) if status_path.is_file() else {'status':'not_started'}


@app.post('/api/projects/{pid}/runs/{rid}/refinement/cancel')
def cancel_refinement(pid: str, rid: str):
    folder = refinement_directory(pid, rid)
    state = read_refinement_state(folder)
    if state.get('status') not in ('running', 'queued') or ACTIVE_RUN != state.get('job_id'):
        raise HTTPException(409, 'No active refinement for this run')
    # Existing prototype runs one heavy task at a time.
    for task in list(RUN_TASKS):
        task.cancel()
    return {'cancel_requested': True}
