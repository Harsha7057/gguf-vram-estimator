# GGUF VRAM Estimator

An **OpenMadurAI** community tool to estimate GPU VRAM, system RAM, KV cache, and quantization fit before downloading local GGUF LLM weights. Includes both a zero-dependency Python CLI (`estimator.py`) and a self-contained, offline-ready dark-mode web calculator (`index.html`) deployable directly to GitHub Pages.

## Features

- **Exact Shared Math:** Both `estimator.py` and `index.html` use identical calculations for model weights, FP16 KV cache, runtime overhead, GPU offload share, and hardware fit verdicts.
- **Built-in Model & Quantization Presets (`presets.json`):**
  - **Models:** Gemma 3 4B, Qwen 2.5 3B, Qwen 2.5 7B, Llama 3.2 3B, Mistral 7B v0.3 (plus custom parameter overrides).
  - **Quantizations:** `FP16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M` (recommended), `Q3_K_M`, and `IQ2_XS` with quality notes.
- **Fit Verdicts:**
  - `FULL GPU OFFLOAD` — total memory fits within GPU VRAM.
  - `HYBRID GPU + CPU OFFLOAD` — exceeds VRAM, fits within combined GPU VRAM + System RAM.
  - `OUT OF MEMORY / EXCEEDS HARDWARE` — exceeds combined VRAM + System RAM.
- **Quantization Recommendation Matrix (`--recommend`):** Compare all quantizations side-by-side for your target model and hardware.
- **Offline & Build-Free Web UI:** Open `index.html` directly in any browser (`file://`) or host statically on GitHub Pages with zero npm/build steps.

## Memory Estimation Formula

- **Model Weights (GB):**
  $$\text{weights} = \frac{\text{params} \times 10^9 \times (\text{bpw} / 8)}{1024^3}$$
- **KV Cache (GB, FP16):**
  $$\text{kv\_cache} = \frac{2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{ctx} \times 2}{1024^3}$$
- **Total Needed (GB):** `weights + kv_cache + overhead` (default overhead: `0.6 GB`)

## CLI Usage (`estimator.py`)

Requires Python 3.9+ (standard library only, no `pip install` needed).

### 1. Estimate a custom model size on an 8 GB GPU

```bash
python estimator.py --params 7.0 --quant Q4_K_M --ctx 8192 --vram 8 --ram 16
```

### 2. Estimate using a built-in model preset

```bash
python estimator.py --model "Gemma 3 4B" --quant Q5_K_M --ctx 16384 --vram 6 --ram 16
```

### 3. Compare all quantizations with `--recommend`

```bash
python estimator.py --params 7.0 --ctx 8192 --vram 8 --ram 16 --recommend
```

Or using a specific model preset's KV architecture:

```bash
python estimator.py --model "Mistral 7B v0.3" --ctx 32768 --vram 8 --ram 32 --recommend
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model` | `Qwen 2.5 7B` (if `--params` omitted) | Preset name or ID from `presets.json` |
| `--params` | `None` | Model parameters in billions (e.g., `7.0`) |
| `--quant` | `Q4_K_M` | GGUF quantization (`FP16`, `Q8_0`, `Q6_K`, `Q5_K_M`, `Q4_K_M`, `Q3_K_M`, `IQ2_XS`) |
| `--ctx` | `8192` | Context window length in tokens |
| `--vram` | `8.0` | Available GPU VRAM in GB |
| `--ram` | `16.0` | Available system RAM in GB |
| `--overhead` | `0.6` | Runtime overhead buffer in GB |
| `--layers` | Preset / `32` | Override transformer layer count |
| `--kv-heads` | Preset / `8` | Override KV attention heads |
| `--head-dim` | Preset / `128` | Override attention head dimension |
| `--recommend` | `False` | Print comparison matrix across all quantizations |

## Running the Web UI Locally

- **Offline:** Double-click `index.html` or open it directly in your browser (`file:///.../index.html`). All presets are embedded so it works without an internet connection.
- **Local HTTP server (optional):**
  ```bash
  python -m http.server 8000
  ```
  Then open `http://localhost:8000`.

## Deploying to GitHub Pages (Live URL)

1. Push this repository to GitHub:
   ```bash
   git remote add origin https://github.com/<your-username>/gguf-vram-estimator.git
   git branch -M main
   git push -u origin main
   ```
2. Open your repository on GitHub and go to **Settings → Pages**.
3. Under **Build and deployment → Source**, select **Deploy from a branch**.
4. Select branch **`main`** and folder **`/ (root)`**, then click **Save**.
5. After ~1 minute, your live calculator will be available at:
   ```text
   https://<your-username>.github.io/gguf-vram-estimator/
   ```

## License

MIT License — see [LICENSE](LICENSE).
