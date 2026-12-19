# Fork releases

Tagged releases on `fast` are built and published by [.github/workflows/fast-release.yml](../../.github/workflows/fast-release.yml). Unlike upstream's `release.yml`, it does not run on every branch push; it runs only when a `fast-*` tag is pushed or when triggered manually via `workflow_dispatch`.

## Cutting a release

1. Ensure `fast` is pushed and clean at the commit you want to release.
2. Optionally run **Fast Release** from GitHub Actions (`workflow_dispatch`) with `publish: false` to verify all platform builds before tagging.
3. Create and push an annotated `fast-*` tag (for example `fast-p2.5`):

```sh
git tag -a fast-p2.5 -m "fast-llama.cpp Phase 2.5 release"
git push origin fast-p2.5
```

Pushing the tag builds the embedded chat UI and portable release archives (`-DGGML_BACKEND_DL=ON`, `-DGGML_NATIVE=OFF`, `-DGGML_CPU_ALL_VARIANTS=ON`, `$ORIGIN` / `@loader_path` rpath), generates `SHA256SUMS.txt`, and publishes a GitHub Release with:

- Linux `x64`: CUDA 13.5 (+ `cudart`), CUDA 12.8 (+ `cudart`), Vulkan, CPU
- Linux `arm64`: CUDA 13.5 (+ `cudart`, e.g. GB10 / Grace), Vulkan, CPU
- macOS `arm64`: Apple Silicon with embedded Metal
- Windows `x64`: CUDA 13.5 (+ `cudart`), CUDA 12.4 (+ `cudart`), CPU
- Windows `arm64`: CUDA 13.5 (+ `cudart`), CPU

## Installing a release

Users can install directly from raw GitHub URLs:

```sh
# Linux / macOS
curl -LsSf https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.sh | sh

# Pin a specific tag or backend
curl -LsSf https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.sh | sh -s -- --version fast-p2.5 --backend cuda

# Windows (PowerShell)
irm https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.ps1 | iex
```

Both scripts resolve the latest release via the `https://github.com/pmeenan/llama.cpp/releases/latest` redirect (no GitHub API rate limit), verify downloaded archives against `SHA256SUMS.txt`, extract the binaries and companion CUDA runtime libraries together, and expose the `llama-*` executables on `PATH`.
