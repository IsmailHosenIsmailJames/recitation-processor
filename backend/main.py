import os
import uuid
import json
import logging
import asyncio
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.device import (
    DEVICE, TORCH_DTYPE, COMPUTE_TYPE,
    get_cpu_config, get_num_workers, get_threads_per_worker,
    get_default_model_choice
)
from backend.quran_data import get_surah_list, get_surah_data
from backend.audio_utils import (
    check_ffmpeg_installed,
    get_audio_duration_sec,
    format_duration,
    normalize_to_16k_wav,
    suggest_split_points,
    suggest_split_points_with_silences,
    slice_audio_into_parts,
    is_video_file
)
from backend.pipeline import (
    run_alignment_pipeline,
    run_multi_segment_pipeline,
    get_models_info,
    invalidate_model_cache
)
from backend.auto_detect import detect_recitation_segments

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("recitation_processor")

app = FastAPI(title="Quran Audio Forced Aligner & Timestamp Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.environ.get("RECITATION_DATA_DIR") or BASE_DIR
UPLOADS_DIR = os.path.join(DATA_ROOT, "uploads")
OUTPUTS_DIR = os.path.join(DATA_ROOT, "outputs")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# In-memory job tracking store
# job_id -> { "status": "...", "progress": 0, "message": "...", "result": ..., "subscribers": [...] }
JOBS: Dict[str, Dict[str, Any]] = {}

def save_job_meta(job: Dict[str, Any]):
    """Persists job metadata to disk in JSON format so state survives backend restarts."""
    try:
        job_id = job.get("job_id")
        if not job_id:
            return
        job_dir = os.path.join(UPLOADS_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        meta_path = os.path.join(job_dir, "job_meta.json")
        # Exclude non-serializable objects (like asyncio.Queue)
        serializable = {k: v for k, v in job.items() if k != "events"}
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"Could not persist job meta for {job.get('job_id')}: {e}")

def load_job_from_disk(job_id: str) -> Optional[Dict[str, Any]]:
    """Loads a previously saved job from disk into memory."""
    meta_path = os.path.join(UPLOADS_DIR, job_id, "job_meta.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            data["events"] = asyncio.Queue()
            JOBS[job_id] = data
            return data
        except Exception as e:
            logger.warning(f"Error loading job {job_id} from disk: {e}")
    return None

def ensure_job(job_id: str) -> Dict[str, Any]:
    """Retrieves a job by ID from memory or disk, or raises 404."""
    if job_id not in JOBS:
        load_job_from_disk(job_id)
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]

@app.on_event("startup")
def startup_load_persisted_jobs():
    """Restores all existing jobs from disk storage upon server startup."""
    count = 0
    if os.path.exists(UPLOADS_DIR):
        for entry in os.listdir(UPLOADS_DIR):
            job_path = os.path.join(UPLOADS_DIR, entry)
            if os.path.isdir(job_path):
                if load_job_from_disk(entry):
                    count += 1
    logger.info(f"Restored {count} persisted job(s) from disk storage.")

class AlignRequest(BaseModel):
    job_id: str
    surah_number: int
    start_ayah: Optional[int] = 1
    end_ayah: Optional[int] = None
    has_istiadha: Optional[bool] = True
    has_basmala: Optional[bool] = True
    split_points: List[float] = []
    recitation_start_sec: Optional[float] = None
    model_choice: Optional[str] = None

class RecitationSegment(BaseModel):
    segment_id: int
    label: Optional[str] = None
    surah_number: int
    start_ayah: int = 1
    end_ayah: Optional[int] = None
    start_sec: float
    end_sec: float
    has_istiadha: bool = True
    has_basmala: bool = True

class MultiSegmentAlignRequest(BaseModel):
    job_id: str
    mode: str = "salat_jammat"
    segments: List[RecitationSegment]
    model_choice: Optional[str] = None

class AutoDetectRequest(BaseModel):
    job_id: str
    model_choice: Optional[str] = None

class HardwareConfigPayload(BaseModel):
    threads: int

@app.get("/api/models")
def api_models():
    """Returns available models catalog, active model, and hardware recommendation."""
    return get_models_info()

@app.get("/api/health")
def api_health():
    """Returns system status, ffmpeg detection, and hardware acceleration details."""
    ffmpeg_ok = check_ffmpeg_installed()
    config = get_cpu_config()
    info = config.get_info()
    return {
        "status": "healthy",
        "ffmpeg_installed": ffmpeg_ok,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "cpu_count": info["logical_threads"],
        "physical_cores": info["physical_cores"],
        "cpu_model": info["cpu_model"],
        "active_threads": info["active_threads"],
        "parallel_workers": info["num_workers"],
        "threads_per_worker": info["threads_per_worker"],
        "cpu_percent": info["cpu_percent"],
        "ram_total_gb": info["ram_total_gb"],
        "ram_available_gb": info["ram_available_gb"],
        "python_version": "3.11"
    }

@app.get("/api/hardware")
def api_hardware():
    """Returns detailed hardware specs, core count, threads, and current utilization."""
    config = get_cpu_config()
    return config.get_info()

@app.post("/api/hardware/config")
def api_hardware_config(payload: HardwareConfigPayload):
    """Dynamically adjusts CPU thread and worker allocation from the UI."""
    config = get_cpu_config()
    updated = config.set_threads(payload.threads)
    invalidate_model_cache()
    return updated

@app.get("/api/surahs")
def api_surahs():
    """Returns metadata for all 114 Surahs for the UI dropdown."""
    return get_surah_list()

@app.get("/api/surah/{surah_number}")
def api_surah_detail(surah_number: int):
    """Fetches canonical Uthmani text of a Surah (cached locally)."""
    if not (1 <= surah_number <= 114):
        raise HTTPException(status_code=400, detail="Surah number must be 1 to 114")
    try:
        return get_surah_data(surah_number)
    except Exception as e:
        logger.error(f"Error fetching Surah {surah_number}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    surah_number: Optional[int] = Form(1),
    start_ayah: int = Form(1),
    end_ayah: Optional[int] = Form(None),
    has_istiadha: bool = Form(True),
    has_basmala: bool = Form(True),
    model_choice: Optional[str] = Form(None)
):
    """
    Step 1: Audio Upload & Normalization.
    Converts incoming audio to standard 16kHz mono PCM WAV.
    Returns duration, formatted duration, model choice, and initial metadata.
    """
    if not (1 <= surah_number <= 114):
        raise HTTPException(status_code=400, detail="Invalid Surah number")

    job_id = str(uuid.uuid4())
    job_dir = os.path.join(UPLOADS_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    chosen_model = model_choice or get_default_model_choice()
    orig_ext = os.path.splitext(file.filename)[1].lower() or ".mp3"
    is_video = is_video_file(file.filename)
    raw_path = os.path.join(job_dir, f"original{orig_ext}")
    normalized_path = os.path.join(job_dir, "normalized_16k.wav")

    logger.info(f"Uploading file '{file.filename}' (is_video={is_video}) for Surah {surah_number} (Ayahs {start_ayah}-{end_ayah}, model '{chosen_model}') job {job_id}...")
    with open(raw_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)

    try:
        normalize_to_16k_wav(raw_path, normalized_path)
        duration_sec = get_audio_duration_sec(normalized_path)
    except Exception as e:
        logger.error(f"Normalization failed for job {job_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Audio processing error: {e}")

    duration_str = format_duration(duration_sec)
    msg_media = "Video audio extracted" if is_video else "Audio normalized"

    JOBS[job_id] = {
        "job_id": job_id,
        "surah_number": surah_number,
        "start_ayah": start_ayah,
        "end_ayah": end_ayah,
        "has_istiadha": has_istiadha,
        "has_basmala": has_basmala,
        "model_choice": chosen_model,
        "normalized_wav": normalized_path,
        "raw_path": raw_path,
        "filename": file.filename,
        "is_video": is_video,
        "media_type": "video" if is_video else "audio",
        "video_url": f"/api/video/{job_id}" if is_video else None,
        "audio_url": f"/api/audio/{job_id}",
        "duration_sec": duration_sec,
        "duration_formatted": duration_str,
        "status": "ready_for_splitting",
        "progress": 0,
        "stage": "idle",
        "message": f"{msg_media} ({duration_str}). Model: {chosen_model}.",
        "result": None,
        "events": asyncio.Queue()
    }
    save_job_meta(JOBS[job_id])

    return {
        "job_id": job_id,
        "surah_number": surah_number,
        "start_ayah": start_ayah,
        "end_ayah": end_ayah,
        "has_istiadha": has_istiadha,
        "has_basmala": has_basmala,
        "model_choice": chosen_model,
        "filename": file.filename,
        "is_video": is_video,
        "media_type": "video" if is_video else "audio",
        "video_url": f"/api/video/{job_id}" if is_video else None,
        "audio_url": f"/api/audio/{job_id}",
        "duration_sec": duration_sec,
        "duration_formatted": duration_str
    }

@app.get("/api/job/{job_id}")
def api_get_job(job_id: str):
    """Returns metadata for an existing or restored job."""
    job = ensure_job(job_id)
    wav_path = job.get("normalized_wav", "")
    if not os.path.exists(wav_path):
        raise HTTPException(status_code=404, detail="Audio file no longer exists on disk")
    return {
        "job_id": job["job_id"],
        "surah_number": job.get("surah_number", 1),
        "start_ayah": job.get("start_ayah", 1),
        "end_ayah": job.get("end_ayah"),
        "has_istiadha": job.get("has_istiadha", True),
        "has_basmala": job.get("has_basmala", True),
        "model_choice": job.get("model_choice"),
        "filename": job.get("filename"),
        "is_video": job.get("is_video", False),
        "media_type": job.get("media_type", "audio"),
        "video_url": job.get("video_url"),
        "audio_url": job.get("audio_url", f"/api/audio/{job_id}"),
        "duration_sec": job.get("duration_sec", 0.0),
        "duration_formatted": job.get("duration_formatted", "00:00:00"),
        "status": job.get("status"),
        "progress": job.get("progress", 0),
        "stage": job.get("stage", "idle"),
        "message": job.get("message", ""),
        "has_result": bool(job.get("result")),
        "mode": job.get("mode", "single"),
        "split_points": job.get("split_points", []),
        "salat_segments": job.get("salat_segments", job.get("segments", [])),
        "auto_detect_status": job.get("auto_detect_status"),
        "auto_detect_result": job.get("auto_detect_result")
    }

@app.post("/api/job/{job_id}/save-state")
def api_save_job_client_state(job_id: str, payload: Dict[str, Any]):
    """Saves user selections, split points, or salat segments to server-side job storage."""
    job = ensure_job(job_id)
    if "mode" in payload:
        job["mode"] = payload["mode"]
    if "split_points" in payload:
        job["split_points"] = payload["split_points"]
    if "salat_segments" in payload:
        job["salat_segments"] = payload["salat_segments"]
    if "surah_number" in payload:
        job["surah_number"] = payload["surah_number"]
    if "start_ayah" in payload:
        job["start_ayah"] = payload["start_ayah"]
    if "end_ayah" in payload:
        job["end_ayah"] = payload["end_ayah"]
    if "has_istiadha" in payload:
        job["has_istiadha"] = payload["has_istiadha"]
    if "has_basmala" in payload:
        job["has_basmala"] = payload["has_basmala"]
    if "model_choice" in payload:
        job["model_choice"] = payload["model_choice"]
    save_job_meta(job)
    return {"status": "saved", "job_id": job_id}

@app.api_route("/api/audio/{job_id}", methods=["GET", "HEAD"])
def api_serve_audio(job_id: str):
    """Streams the normalized WAV audio for WaveSurfer playback with range support."""
    job = ensure_job(job_id)
    audio_path = job["normalized_wav"]
    if not os.path.exists(audio_path):
        raise HTTPException(status_code=404, detail="Audio file not found on disk")
    return FileResponse(audio_path, media_type="audio/wav")

@app.api_route("/api/video/{job_id}", methods=["GET", "HEAD"])
def api_serve_video(job_id: str):
    """Streams the uploaded video file for synchronized video recitation playback."""
    job = ensure_job(job_id)
    raw_path = job["raw_path"]
    if not os.path.exists(raw_path):
        raise HTTPException(status_code=404, detail="Video file not found on disk")
    
    ext = os.path.splitext(raw_path)[1].lower()
    mime_types = {
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".m4v": "video/mp4",
        ".avi": "video/x-msvideo",
        ".3gp": "video/3gpp",
        ".flv": "video/x-flv"
    }
    media_type = mime_types.get(ext, "video/mp4")
    return FileResponse(raw_path, media_type=media_type)

@app.post("/api/suggest-splits")
def api_suggest_splits(payload: Dict[str, Any]):
    """Uses FFmpeg silence detection to propose split points at natural pauses."""
    job_id = payload.get("job_id")
    if not job_id:
        raise HTTPException(status_code=404, detail="Invalid job_id")
    job = ensure_job(job_id)

    normalized_wav = job["normalized_wav"]
    target_part_duration_min = payload.get("target_part_duration_min")
    num_parts = payload.get("num_parts")
    try:
        suggested, silences_found = suggest_split_points_with_silences(
            normalized_wav,
            target_part_duration_min=float(target_part_duration_min) if target_part_duration_min is not None else None,
            num_parts=int(num_parts) if num_parts is not None else None
        )
        return {
            "job_id": job_id,
            "suggested_splits": suggested,
            "count": len(suggested),
            "silences_found": silences_found
        }
    except Exception as e:
        logger.error(f"Error suggesting splits: {e}")
        raise HTTPException(status_code=500, detail=str(e))

def _run_alignment_task(
    job_id: str,
    split_points: List[float],
    recitation_start_sec: Optional[float] = None,
    start_ayah: int = 1,
    end_ayah: Optional[int] = None,
    has_istiadha: bool = True,
    has_basmala: bool = True,
    model_choice: Optional[str] = None
):
    """Background worker for alignment."""
    job = ensure_job(job_id)
    if not job:
        return

    queue: asyncio.Queue = job["events"]
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def progress_callback(info: Dict[str, Any]):
        job["stage"] = info.get("stage", "aligning")
        job["progress"] = info.get("percent", 0)
        job["message"] = info.get("message", "")
        # Push to SSE queue if present
        if queue is not None:
            loop.run_until_complete(queue.put(info))

    try:
        normalized_wav = job["normalized_wav"]
        surah_number = job["surah_number"]
        parts_dir = os.path.join(UPLOADS_DIR, job_id, "parts")

        # Slice audio into parts
        parts_meta = slice_audio_into_parts(normalized_wav, split_points, parts_dir)
        job["parts_meta"] = parts_meta

        chosen_model = model_choice or job.get("model_choice") or get_default_model_choice()
        job["model_choice"] = chosen_model

        # Execute 4-Stage AI Pipeline
        result = run_alignment_pipeline(
            normalized_wav_path=normalized_wav,
            surah_number=surah_number,
            parts_meta=parts_meta,
            progress_callback=progress_callback,
            recitation_start_sec=recitation_start_sec,
            start_ayah=start_ayah,
            end_ayah=end_ayah,
            expect_istiadha=has_istiadha,
            expect_basmala=has_basmala,
            model_choice=chosen_model
        )

        result["is_video"] = job.get("is_video", False)
        result["video_url"] = job.get("video_url")
        result["audio_url"] = f"/api/audio/{job_id}"
        result["filename"] = job.get("filename")
        job["result"] = result
        job["status"] = "completed"
        job["stage"] = "complete"
        job["progress"] = 100
        job["message"] = "Alignment finished successfully!"

        # Save to outputs directory
        suffix = f"_ayahs_{start_ayah}_to_{end_ayah}" if (start_ayah > 1 or end_ayah) else ""
        out_path = os.path.join(OUTPUTS_DIR, f"surah_{surah_number}{suffix}_timestamps.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        job["output_file"] = out_path
        save_job_meta(job)

        if queue is not None:
            loop.run_until_complete(queue.put({"stage": "complete", "percent": 100, "message": "All done!"}))

    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}", exc_info=True)
        job["status"] = "failed"
        job["error"] = str(e)
        job["message"] = f"Alignment error: {e}"
        save_job_meta(job)
        if queue is not None:
            loop.run_until_complete(queue.put({"stage": "failed", "percent": job["progress"], "message": str(e)}))
    finally:
        loop.close()

@app.post("/api/align")
def api_start_align(req: AlignRequest, background_tasks: BackgroundTasks):
    """
    Step 3/4: Dispatches the 4-Stage AI alignment pipeline as a background task.
    """
    job_id = req.job_id
    job = ensure_job(job_id)

    job["status"] = "processing"
    job["progress"] = 0
    job["stage"] = "starting"
    job["message"] = "Starting alignment pipeline..."
    job["mode"] = "single"
    job["split_points"] = req.split_points

    start_ayah = req.start_ayah if req.start_ayah is not None else job.get("start_ayah", 1)
    end_ayah = req.end_ayah if req.end_ayah is not None else job.get("end_ayah", None)
    has_istiadha = req.has_istiadha if req.has_istiadha is not None else job.get("has_istiadha", True)
    has_basmala = req.has_basmala if req.has_basmala is not None else job.get("has_basmala", True)
    model_choice = req.model_choice or job.get("model_choice") or get_default_model_choice()
    job["surah_number"] = req.surah_number
    job["start_ayah"] = start_ayah
    job["end_ayah"] = end_ayah
    job["has_istiadha"] = has_istiadha
    job["has_basmala"] = has_basmala
    job["model_choice"] = model_choice
    save_job_meta(job)

    background_tasks.add_task(
        _run_alignment_task,
        job_id,
        req.split_points,
        req.recitation_start_sec,
        start_ayah,
        end_ayah,
        has_istiadha,
        has_basmala,
        model_choice
    )

    return {
        "status": "started",
        "job_id": job_id,
        "parts_count": len(req.split_points) + 1,
        "start_ayah": start_ayah,
        "end_ayah": end_ayah,
        "model_choice": model_choice
    }

def _run_multi_segment_alignment_task(
    job_id: str,
    segments: List[Dict[str, Any]],
    model_choice: Optional[str] = None
):
    """Background worker for Salat Jama'ah / Multi-Segment alignment."""
    job = ensure_job(job_id)
    if not job:
        return

    queue: asyncio.Queue = job["events"]
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def progress_callback(info: Dict[str, Any]):
        job["stage"] = info.get("stage", "aligning")
        job["progress"] = info.get("percent", 0)
        job["message"] = info.get("message", "")
        if queue is not None:
            loop.run_until_complete(queue.put(info))

    try:
        normalized_wav = job["normalized_wav"]
        work_dir = os.path.join(UPLOADS_DIR, job_id, "segments")
        chosen_model = model_choice or job.get("model_choice") or get_default_model_choice()
        job["model_choice"] = chosen_model

        result = run_multi_segment_pipeline(
            normalized_wav_path=normalized_wav,
            segments=segments,
            work_dir=work_dir,
            progress_callback=progress_callback,
            model_choice=chosen_model
        )

        result["is_video"] = job.get("is_video", False)
        result["video_url"] = job.get("video_url")
        result["audio_url"] = f"/api/audio/{job_id}"
        result["filename"] = job.get("filename")

        job["result"] = result
        job["status"] = "completed"
        job["stage"] = "complete"
        job["progress"] = 100
        job["message"] = "Salat alignment finished successfully!"

        out_path = os.path.join(OUTPUTS_DIR, f"salat_jammat_{job_id[:8]}_timestamps.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        job["output_file"] = out_path
        save_job_meta(job)

        if queue is not None:
            loop.run_until_complete(queue.put({"stage": "complete", "percent": 100, "message": "All done!"}))

    except Exception as e:
        logger.error(f"Multi-segment job {job_id} failed: {e}", exc_info=True)
        job["status"] = "failed"
        job["error"] = str(e)
        job["message"] = f"Alignment error: {e}"
        save_job_meta(job)
        if queue is not None:
            loop.run_until_complete(queue.put({"stage": "failed", "percent": job["progress"], "message": str(e)}))
    finally:
        loop.close()

@app.post("/api/align-multi")
def api_start_multi_align(req: MultiSegmentAlignRequest, background_tasks: BackgroundTasks):
    """
    Dispatches multi-segment forced alignment for Salat Jama'ah prayer recitations.
    """
    job_id = req.job_id
    job = ensure_job(job_id)

    job["status"] = "processing"
    job["progress"] = 0
    job["stage"] = "starting"
    job["message"] = "Starting Salat Jama'ah alignment pipeline..."
    job["mode"] = req.mode

    model_choice = req.model_choice or job.get("model_choice") or get_default_model_choice()
    job["model_choice"] = model_choice

    seg_dicts = [s.model_dump() for s in req.segments]
    job["salat_segments"] = seg_dicts
    save_job_meta(job)

    background_tasks.add_task(
        _run_multi_segment_alignment_task,
        job_id,
        seg_dicts,
        model_choice
    )

    return {
        "status": "started",
        "job_id": job_id,
        "mode": req.mode,
        "segments_count": len(req.segments),
        "model_choice": model_choice
    }

def _run_auto_detect_task(
    job_id: str,
    model_choice: Optional[str] = None
):
    """Background worker for automatic Surah, Ayah range, and multi-segment detection."""
    job = ensure_job(job_id)
    if not job:
        return

    queue: asyncio.Queue = job["events"]
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def progress_callback(info: Dict[str, Any]):
        job["stage"] = info.get("stage", "auto_detecting")
        job["progress"] = info.get("percent", 0)
        job["message"] = info.get("message", "")
        if queue is not None:
            loop.run_until_complete(queue.put(info))

    try:
        normalized_wav = job["normalized_wav"]
        chosen_model = model_choice or job.get("model_choice") or get_default_model_choice()
        job["model_choice"] = chosen_model

        detect_res = detect_recitation_segments(
            normalized_wav_path=normalized_wav,
            model_choice=chosen_model,
            progress_callback=progress_callback,
        )
        job["auto_detect_result"] = detect_res
        job["auto_detect_status"] = "completed"
        job["status"] = "ready_for_splitting"
        job["stage"] = "auto_detect_done"
        job["progress"] = 100
        job["message"] = detect_res.get("summary", "Auto-detection finished.")

        segs = detect_res.get("segments") or []
        if len(segs) == 1:
            s0 = segs[0]
            job["mode"] = "single"
            job["surah_number"] = s0["surah_number"]
            job["start_ayah"] = s0["start_ayah"]
            job["end_ayah"] = s0["end_ayah"]
            job["has_istiadha"] = s0["has_istiadha"]
            job["has_basmala"] = s0["has_basmala"]
        elif len(segs) > 1:
            job["mode"] = "salat_jammat"
            job["salat_segments"] = segs

        save_job_meta(job)
        if queue is not None:
            loop.run_until_complete(queue.put({
                "stage": "auto_detect_done",
                "percent": 100,
                "message": job["message"],
                "auto_detect_result": detect_res
            }))
    except Exception as e:
        logger.error(f"Auto-detect job {job_id} failed: {e}", exc_info=True)
        job["auto_detect_status"] = "failed"
        job["auto_detect_error"] = str(e)
        job["stage"] = "failed"
        job["message"] = f"Auto-detection error: {e}"
        save_job_meta(job)
        if queue is not None:
            loop.run_until_complete(queue.put({"stage": "failed", "percent": job.get("progress", 0), "message": str(e)}))
    finally:
        loop.close()

@app.post("/api/auto-detect")
def api_start_auto_detect(req: AutoDetectRequest, background_tasks: BackgroundTasks):
    """
    Runs automatic Surah & Ayah-range detection (including multi-segment Jumu'ah cuts)
    in the background and streams progress via /api/progress/{job_id}.
    """
    job_id = req.job_id
    job = ensure_job(job_id)

    job["auto_detect_status"] = "processing"
    job["auto_detect_error"] = None
    job["auto_detect_result"] = None
    job["progress"] = 0
    job["stage"] = "auto_detect_init"
    job["message"] = "Starting automatic Quran Surah & Ayah detection..."
    chosen_model = req.model_choice or job.get("model_choice") or get_default_model_choice()
    job["model_choice"] = chosen_model
    # Drain stale events from queue before starting
    q: asyncio.Queue = job["events"]
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break
    save_job_meta(job)

    background_tasks.add_task(_run_auto_detect_task, job_id, chosen_model)
    return {
        "status": "started",
        "job_id": job_id,
        "model_choice": chosen_model
    }

@app.get("/api/auto-detect/{job_id}")
def api_get_auto_detect(job_id: str):
    """Polls the result of an automatic Surah/Ayah detection job."""
    job = ensure_job(job_id)
    st = job.get("auto_detect_status")
    if st == "failed":
        raise HTTPException(status_code=500, detail=job.get("auto_detect_error") or "Auto-detection failed")
    if st != "completed" or not job.get("auto_detect_result"):
        return JSONResponse(
            status_code=202,
            content={
                "status": st or "idle",
                "progress": job.get("progress", 0),
                "message": job.get("message", "")
            }
        )
    return job["auto_detect_result"]

@app.get("/api/progress/{job_id}")
async def api_progress_sse(job_id: str, request: Request):
    """
    Server-Sent Events (SSE) endpoint for real-time progress updates.
    """
    job = ensure_job(job_id)
    queue: asyncio.Queue = job["events"]

    async def event_generator():
        # First send immediate current state
        init_data = json.dumps({
            "stage": job.get("stage", "init"),
            "percent": job.get("progress", 0),
            "message": job.get("message", "Processing..."),
            "status": job.get("status", "running")
        })
        yield f"data: {init_data}\n\n"

        while True:
            if await request.is_disconnected():
                break

            try:
                # Wait for next event with a timeout for keepalive
                event_data = await asyncio.wait_for(queue.get(), timeout=2.0)
                event_data["status"] = job.get("status", "running")
                yield f"data: {json.dumps(event_data)}\n\n"

                if event_data.get("stage") in ("complete", "completed", "auto_detect_done", "failed"):
                    break
            except asyncio.TimeoutError:
                # Keepalive heartbeat
                yield f": keepalive\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/api/result/{job_id}")
def api_get_result(job_id: str):
    """Fetches final alignment JSON result."""
    job = ensure_job(job_id)
    if job.get("status") == "failed":
        raise HTTPException(status_code=500, detail=job.get("error") or job.get("message", "Alignment failed"))
    if job.get("status") != "completed" or not job.get("result"):
        return JSONResponse(status_code=202, content={"status": job.get("status", "processing"), "message": job.get("message", "")})
    return job["result"]

@app.get("/api/export/{job_id}")
def api_export_json(job_id: str):
    """Downloads surah_{number}_timestamps.json or salat_jammat_{job_id}_timestamps.json."""
    job = ensure_job(job_id)
    out_path = job.get("output_file")
    if not out_path or not os.path.exists(out_path):
        raise HTTPException(status_code=404, detail="Output file not ready")

    mode = job.get("mode", "single")
    if mode == "salat_jammat":
        filename = f"salat_jammat_{job_id[:8]}_timestamps.json"
    else:
        surah_num = job.get("surah_number", 1)
        filename = f"surah_{surah_num}_timestamps.json"

    return FileResponse(
        out_path,
        media_type="application/json",
        filename=filename,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )

# Mount frontend static files and root index
DIST_DIR = os.path.join(FRONTEND_DIR, "dist")

if os.path.exists(DIST_DIR):
    assets_dir = os.path.join(DIST_DIR, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    app.mount("/static", StaticFiles(directory=DIST_DIR), name="static")
elif os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

PUBLIC_DIR = os.path.join(FRONTEND_DIR, "public")
ROOT_STATIC_FILES = {
    "logo.png": "image/png",
    "favicon.png": "image/png",
    "favicon.ico": "image/x-icon",
    "apple-touch-icon.png": "image/png",
}

def _serve_root_asset(filename: str):
    media_type = ROOT_STATIC_FILES[filename]
    for base in (DIST_DIR, PUBLIC_DIR):
        path = os.path.join(base, filename)
        if os.path.exists(path):
            return FileResponse(path, media_type=media_type)
    raise HTTPException(status_code=404, detail=f"{filename} not found")

@app.get("/logo.png")
def serve_logo():
    return _serve_root_asset("logo.png")

@app.get("/favicon.png")
def serve_favicon_png():
    return _serve_root_asset("favicon.png")

@app.get("/favicon.ico")
def serve_favicon_ico():
    return _serve_root_asset("favicon.ico")

@app.get("/apple-touch-icon.png")
def serve_apple_touch_icon():
    return _serve_root_asset("apple-touch-icon.png")

@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_file = os.path.join(DIST_DIR, "index.html") if os.path.exists(DIST_DIR) else os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Frontend index.html not found</h1>"
