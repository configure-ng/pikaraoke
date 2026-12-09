"""The stem worker: separates vocals from music, and tracks the vocals' pitch.

    python -m pikaraoke.pipeline.workers.stem_worker MODEL_DIR

Separation uses a MelBand RoFormer (the lead vocals out, the rest of the
music left as the karaoke track); pitch is tracked with CREPE for the note
charts. Both are PyTorch networks, run on the graphics card when there is one
(NVIDIA through CUDA, AMD through ROCm), else the CPU. See protocol.py for
how the server talks to it.
"""

import gc
import json
import logging
import os
import subprocess
import threading
from pathlib import Path

import numpy as np

from pikaraoke.pipeline.config import SEPARATION_MODEL
from pikaraoke.pipeline.workers.protocol import Cancelled, serve

PITCH_SAMPLERATE = 16000
PITCH_HOP_S = 0.01
# A singing voice: a low bass to a high soprano.
MIN_HZ = 65.0
MAX_HZ = 1100.0
# Vocals quieter than this under the stem's loud parts are the separator's
# leftovers from the music, not singing.
_QUIET_DB = -35.0
# Frames pitch-tracked at once on the graphics card.
_PITCH_BATCH = 512


class _State:
    def __init__(self, model_dir: str) -> None:
        import torch
        from audio_separator.separator import Separator

        self.device = _device(torch)
        self.separator = Separator(
            log_level=logging.WARNING,
            model_file_dir=model_dir,
            output_format="WAV",
            # Half precision: 6x faster on a graphics card, and the stems are as good.
            use_autocast=True,
        )
        self.model: str | None = None

    def use_model(self, name: str) -> None:
        """Load a separator model, dropping the last one first: two at once
        need twice the graphics memory."""
        if name == self.model:
            return
        logging.info(f"Loading separator model {name}")
        self.model = None
        self.separator.model_instance = None
        _free(self.device)
        self.separator.load_model(model_filename=name)
        _free(self.device)
        self.model = name


def _device(torch):
    if not torch.cuda.is_available():
        return torch.device("cpu")
    # For testing that a song fits a smaller card than this one.
    cap = os.environ.get("PIKARAOKE_CHART_MAX_VRAM_GB")
    if cap:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(cap) * 2**30 / total))
    return torch.device("cuda")


def _free(device) -> None:
    import torch

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def separate(state: _State, wav: str, out_dir: str, model: str, cancel: threading.Event) -> dict:
    """Split a WAV into its vocals and the rest, as WAVs in out_dir, and how
    much quieter the vocals are than the rest (dB): a karaoke track's
    "vocals" are the separator's faint leftovers, far below the music."""
    state.use_model(model)
    instance = state.separator.model_instance
    state.separator.output_dir = instance.output_dir = out_dir
    # The separator catches errors and returns nothing, so a cancel is
    # remembered here rather than trusted to come back out.
    cancelled = threading.Event()

    def check(_module, _inputs):
        if cancel.is_set():
            cancelled.set()
            raise Cancelled()

    handle = instance.model_run.register_forward_pre_hook(check)
    try:
        outputs = state.separator.separate(wav)
    finally:
        handle.remove()
        instance.clear_gpu_cache()
        instance.clear_file_specific_paths()
        _free(state.device)
    if cancelled.is_set():
        raise Cancelled()
    stems = _identify_stems([os.path.join(out_dir, os.path.basename(p)) for p in outputs])
    stems["vocals_db"] = round(_loud_db(stems["vocals"]) - _loud_db(stems["rest"]), 1)
    return stems


def _loud_db(path: str) -> float:
    """How loud a recording's loud parts are (its 95th-percentile half second), in dB."""
    samples = load_mono(path)
    block = PITCH_SAMPLERATE // 2
    n = max(1, len(samples) // block)
    rms = np.sqrt(np.mean(np.resize(samples, n * block).reshape(n, block) ** 2, axis=1) + 1e-12)
    return float(20 * np.log10(np.percentile(rms, 95)))


def _identify_stems(paths: list[str]) -> dict:
    """Which output is the vocals and which the rest.

    The de-reverb model's outputs are (Noreverb) and (Reverb), and are checked
    first: their names carry the input's, which already says "(Vocals)".
    """
    vocals = rest = None
    for path in paths:
        name = Path(path).name.lower()
        if "(noreverb)" in name:
            vocals = path
        elif "(reverb)" in name:
            rest = path
        elif "instrumental" in name or "no vocal" in name or "(other)" in name:
            rest = path
        elif "vocal" in name:
            vocals = path
    if not vocals or not rest:
        raise RuntimeError(f"Could not tell the stems apart: {paths}")
    return {"vocals": vocals, "rest": rest}


def load_mono(path: str, samplerate: int = PITCH_SAMPLERATE) -> np.ndarray:
    """Any audio file as mono float samples, decoded by ffmpeg."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(samplerate)]
        + ["-f", "f32le", "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def track_pitch(vocals: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    """(MIDI note or NaN, confidence 0-1) every PITCH_HOP_S of the vocals."""
    import torch
    import torchcrepe

    hop = int(PITCH_SAMPLERATE * PITCH_HOP_S)
    # Every batch the same size: AMD cards tune their kernels for each input
    # shape they meet (minutes, once), so a last batch sized by the song's
    # length would be tuned afresh for every song.
    frames = 1 + len(vocals) // hop
    whole_batches = -(-frames // _PITCH_BATCH) * _PITCH_BATCH
    padded_audio = np.pad(vocals, (0, max(0, (whole_batches - 1) * hop - len(vocals) + 1)))
    audio = torch.from_numpy(padded_audio).unsqueeze(0)
    frequency, periodicity = torchcrepe.predict(
        audio,
        PITCH_SAMPLERATE,
        hop_length=hop,
        fmin=MIN_HZ,
        fmax=MAX_HZ,
        model="full",
        # Viterbi smoothing runs on the CPU and takes minutes; chart.py smooths instead.
        decoder=torchcrepe.decode.weighted_argmax,
        return_periodicity=True,
        batch_size=_PITCH_BATCH,
        device=device,
        pad=True,
    )
    periodicity = torchcrepe.filter.median(periodicity, 3)
    frequency = frequency.squeeze(0).cpu().numpy()[:frames]
    confidence = periodicity.squeeze(0).cpu().numpy()[:frames]

    # Loudness per frame: separation leaves faint traces of the music behind.
    padded = np.pad(vocals, (0, max(0, frames * hop - len(vocals))))[: frames * hop]
    rms = np.sqrt(np.mean(padded.reshape(frames, hop) ** 2, axis=1) + 1e-12)
    loud = 20 * np.log10(rms / (np.percentile(rms, 95) + 1e-12))
    confidence = np.where(loud > _QUIET_DB, confidence, 0.0)

    midi = 69 + 12 * np.log2(np.maximum(frequency, 1e-6) / 440)
    return np.where(confidence > 0, midi, np.nan), confidence


def write_pitch(state: _State, vocals_path: str, out_path: str) -> None:
    """The pitch curve a note chart is cut from (see chart.py), as JSON."""
    midi, confidence = track_pitch(load_mono(vocals_path), state.device)
    _free(state.device)
    with open(out_path, "w") as f:
        json.dump(
            {
                "hop": PITCH_HOP_S,
                "midi": [None if np.isnan(m) else round(float(m), 2) for m in midi],
                "confidence": [round(float(c), 2) for c in confidence],
            },
            f,
        )


def _handle(state: _State, job: dict, cancel: threading.Event):
    if job["op"] == "separate":
        return separate(
            state, job["wav"], job["out_dir"], job.get("model") or SEPARATION_MODEL, cancel
        )
    if job["op"] == "pitch":
        return write_pitch(state, job["vocals"], job["out"])
    raise ValueError(f"unknown job {job['op']}")


def _load(args: list[str]) -> _State:
    # Before PyTorch starts CUDA: lets its allocator hand memory back between
    # songs, so this worker and the Whisper one fit one card together.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for name in ("audio_separator", "audio_separator.separator"):
        logging.getLogger(name).setLevel(logging.WARNING)
    state = _State(args[0])
    state.use_model(SEPARATION_MODEL)
    logging.info(f"Stem worker ready on {state.device}")
    return state


def main() -> None:
    import torch

    serve(_load, _handle, fatal=(torch.cuda.OutOfMemoryError, MemoryError))


if __name__ == "__main__":
    main()
