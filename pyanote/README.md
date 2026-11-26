# pyannoteAI transcription

Transcribe with **Whisper large-v2** or **NVIDIA Nemotron 3.5 Transcribe FP8**
and pyannoteAI speaker diarization.

## Install

Requires an NVIDIA GPU, driver >=580, CUDA 13.x, cuDNN 9, and ffmpeg 4–9.
Run from the repository root:

```bash
uv venv pyanote/.venv --python 3.12

export PYA_DOWNLOAD_KEY='your-download-key'
uv pip install --python pyanote/.venv/bin/python \
  --extra-index-url "https://${PYA_DOWNLOAD_KEY}@download.pyannote.ai" \
  -r pyanote/requirements.txt
uv pip install --python pyanote/.venv/bin/python \
  requests
```

## Run

Use a separate API key with **Run jobs** permission:

```bash
export HF_TOKEN='HF_token'
export HF_HOME=/data/models
mkdir /data
export PYA_JOBS_KEY='your-jobs-key'

pyanote/.venv/bin/python pyanote/transcribe.py \
  --warmup-file /data/warmup.wav \
  --audio-file /data/meeting.wav \
  --batch-size 32 \
  --stt-batch-size 16
```

- `--audio-file`: file to transcribe.
- `--warmup-file`: optional short clip processed first; its result is discarded.
- `--batch-size`: diarization batch size (default 8, minimum 8).
- `--stt-backend` selects `whisper` (default) or `nemotron`.
- `--stt-batch-size` sets the ASR batch size (default 8, minimum 1).
- `--mode`: `accuracy` (default), `balance`, or `speed`.
- `-o`: output JSON path (default: `/data/meeting.transcription.json` for this example).

Prints speaker turns and saves JSON with word timestamps and speaker labels.
Timestamped logs show stage starts, completions, and elapsed time.

Whisper uses pyannote's safe cut points for batched transcription with VAD disabled.
Chunks longer than Whisper's context window (30 seconds) are split further to avoid
truncation. If no cut points are supplied, it uses fixed 30-second windows.

## Nemotron FP8 with vLLM

Run vLLM on the same node in a separate Python environment. NVIDIA's reference
setup uses vLLM 0.32.0 with the NeMo Speech plugin and CUDA 13 `nvcc` on `PATH`.
Follow the model card's environment instructions and download the FP8 checkpoint
to the directory used below. NVIDIA validated its reference profile on an
RTX PRO 6000 Blackwell (96 GB). [NVIDIA FP8 environment setup](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8#quantized-runtime-and-environment)

Start the server in that environment. This profile limits context and concurrency
for the pipeline's 30-second clips.

```bash
export VLLM_PLUGINS=nemo_speechlm
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel
vllm serve ./NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 \
  --host 127.0.0.1 --port 8000 \
  --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 \
  --trust-remote-code --dtype bfloat16 --kv-cache-dtype auto \
  --gpu-memory-utilization 0.85 --max-model-len 8192 \
  --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --enable-chunked-prefill --no-enable-prefix-caching \
  --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
  --mm-processor-cache-gb 0 --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":480000}}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":8}' \
  --reasoning-parser nemotron_v3 --trust-request-mm-kwargs \
  --middleware nemo.collections.speechlm2.vllm.salm.ctc_serving.ctc_timestamp_middleware
```

Check the startup logs for `quantization=modelopt`, FP8 encoder linear layers,
and KV-cache dtype `fp8_e4m3`. If both processes use one GPU, leave enough VRAM
for pyannote by tuning vLLM's memory utilization and concurrency. The V1 runner
and NeMo middleware enable CTC word timestamps. [NVIDIA server profile](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8#start-the-server)

Run the full pipeline with Nemotron's CTC word timestamps and pyannote speaker
assignment.

```bash
pyanote/.venv/bin/python pyanote/transcribe.py \
  --stt-backend nemotron --stt-batch-size 8 \
  --warmup-file /data/warmup.wav --audio-file /data/meeting.wav \
  -o /data/meeting.nemotron.transcription.json
```

The client defaults to `http://127.0.0.1:8000/v1`. Use `--nemotron-url` if the
server listens on a different port. Both backends use pyannote's safe cuts and
cap clips at 30 seconds. With Nemotron, `--stt-batch-size` sets the number of
in-flight clip requests available for vLLM to batch.

Use `--stt-only` to benchmark Nemotron on fixed 30-second windows and save clip
text and bounds. This mode skips word alignment and diarization and runs
without a pyannote jobs key.

```bash
pyanote/.venv/bin/python pyanote/transcribe.py \
  --stt-backend nemotron --stt-only --stt-batch-size 8 \
  --warmup-file /data/warmup.wav --audio-file /data/meeting.wav \
  -o /data/meeting.nemotron-asr.json
```

The `Nemotron FP8 ASR finished` log reports elapsed time and audio seconds
processed per wall-clock second (RTFx). The timer includes request encoding and
transport. It includes CTC alignment for the full pipeline. Use enough warm-up
audio to exercise the chosen concurrency before measuring throughput.

### Transcription prompt and context

Nemotron is prompted for a verbatim transcript in the original languages,
including fillers, false starts, repetitions, and language switches. It uses
greedy decoding with temperature zero and thinking disabled.

Use `--context "…"` to describe the topic or setting of the recording in a
sentence or two. You can combine it with the vocabulary dictionary.

```bash
pyanote/.venv/bin/python pyanote/transcribe.py /data/meeting.wav \
  --stt-backend nemotron --dictionary vocabulary.txt \
  --context "Réunion de l'équipe produit sur le déploiement de Visio."
```

Pass `--dictionary vocabulary.txt` with either Nemotron mode. Use a UTF-8 text
file with one name, term, or phrase per line. Blank lines are ignored. For example,
`vocabulary.txt` could contain:

```text
La Suite numérique
Élodie Martin
Visio
```

Both hints are supplied with every clip, including during warm-up. The prompt
asks Nemotron to use them only to resolve ambiguous speech.
[NVIDIA prompt guide](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8#prompt-guide)
