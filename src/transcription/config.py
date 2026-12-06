"""Central configuration.

Every value can be overridden with an environment variable prefixed with
STT_ (for example STT_MODEL_SIZE=medium), or through a .env file.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STT_", env_file=".env", extra="ignore")

    # Speech-to-text engine
    model_size: str = "small"        # tiny | base | small | medium | large-v3
    device: str = "cpu"              # cpu | cuda | auto
    compute_type: str = "int8"       # int8 keeps CPU memory and latency low
    language: str | None = None      # None = auto-detect
    beam_size: int = 5               # 1 = greedy (faster), 5 = more accurate
    vad_filter: bool = True          # skip silence before decoding (speed + fewer hallucinations)
    # Feeding the previous text as a prompt makes wording more consistent but lets one
    # mistake (e.g. a repetition loop) spread into later segments. Off = more robust.
    condition_on_previous_text: bool = False
    # Per-word timing. Lets chunk merging trim stray words picked up from the
    # overlap at word precision; also useful downstream (subtitles, search).
    word_timestamps: bool = True

    # Audio normalization target (what Whisper models expect)
    sample_rate: int = 16_000
    channels: int = 1

    # Input limits
    max_file_mb: int = 500
    max_duration_s: int = 4 * 60 * 60  # 4 hours

    # Long-audio chunking
    chunk_target_s: int = 600        # aim for ~10 minute chunks
    chunk_search_s: int = 30         # look this far back from the target for a silence to cut at
    chunk_overlap_s: float = 2.0     # extra context on each side of a cut

    # HTTP service
    max_concurrent_jobs: int = 1     # transcription is CPU-bound: more than cores/4 only adds contention
    sync_max_duration_s: int = 15 * 60  # longer uploads to POST /transcribe are redirected to /jobs
    job_ttl_s: int = 60 * 60         # finished jobs are forgotten after this long


settings = Settings()
