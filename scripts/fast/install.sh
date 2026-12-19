#!/bin/sh
# Install pre-built fast-llama.cpp binaries from GitHub Releases.
# Usage:
#   curl -LsSf https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.sh | sh
#   curl -LsSf https://raw.githubusercontent.com/pmeenan/llama.cpp/fast/scripts/fast/install.sh | sh -s -- --backend cuda --version fast-p2.5

set -eu

REPO="${LLAMA_REPO:-pmeenan/llama.cpp}"
VERSION="${LLAMA_VERSION:-}"
BACKEND="${LLAMA_BACKEND:-auto}"
CUDA_VERSION="${LLAMA_CUDA_VERSION:-auto}"
INSTALL_DIR="${LLAMA_INSTALL_DIR:-$HOME/.local/share/fast-llama.cpp}"
BIN_DIR="${LLAMA_BIN_DIR:-$HOME/.local/bin}"
INCLUDE_CUDART="${LLAMA_INCLUDE_CUDART:-1}"
SKIP_CHECKSUM="${LLAMA_SKIP_CHECKSUM:-0}"
DRY_RUN=0

usage() {
    cat <<EOF
Install pre-built fast-llama.cpp binaries from GitHub Releases.

Options:
  --version <tag>          Release tag to install (default: latest release)
  --backend <name>         auto, cuda, vulkan, cpu, metal (default: auto)
  --cuda-version <ver>     auto, 13.5, 12.8 (default: auto)
  --install-dir <path>     Directory for binaries and shared libraries
                           (default: \$HOME/.local/share/fast-llama.cpp)
  --bin-dir <path>         Directory for executable symlinks
                           (default: \$HOME/.local/bin)
  --repo <owner/repo>      GitHub repository (default: pmeenan/llama.cpp)
  --no-cudart              Do not download bundled CUDA runtime libraries
  --skip-checksum          Skip SHA256SUMS.txt verification
  --dry-run                Print resolved platform and URLs without installing
  -h, --help               Show this help
EOF
}

log() {
    printf '%s\n' "$*"
}

err() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || err "required command not found: $1"
}

main() {
while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            [ "$#" -ge 2 ] || err "--version requires a value"
            VERSION="$2"
            shift 2
            ;;
        --backend)
            [ "$#" -ge 2 ] || err "--backend requires a value"
            BACKEND="$2"
            shift 2
            ;;
        --cuda-version)
            [ "$#" -ge 2 ] || err "--cuda-version requires a value"
            CUDA_VERSION="$2"
            shift 2
            ;;
        --install-dir)
            [ "$#" -ge 2 ] || err "--install-dir requires a value"
            INSTALL_DIR="$2"
            shift 2
            ;;
        --bin-dir)
            [ "$#" -ge 2 ] || err "--bin-dir requires a value"
            BIN_DIR="$2"
            shift 2
            ;;
        --repo)
            [ "$#" -ge 2 ] || err "--repo requires a value"
            REPO="$2"
            shift 2
            ;;
        --no-cudart)
            INCLUDE_CUDART=0
            shift
            ;;
        --skip-checksum)
            SKIP_CHECKSUM=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "unknown argument: $1 (use --help)"
            ;;
    esac
done

DOWNLOADER=""
if command -v curl >/dev/null 2>&1; then
    DOWNLOADER="curl"
elif command -v wget >/dev/null 2>&1; then
    DOWNLOADER="wget"
else
    err "curl or wget is required"
fi

need_cmd tar

download_file() {
    url="$1"
    dest="$2"
    if [ "$DOWNLOADER" = "curl" ]; then
        curl -fL --retry 3 --retry-delay 2 -o "$dest" "$url"
    else
        wget -q -O "$dest" "$url"
    fi
}

resolve_latest_version() {
    latest_url="https://github.com/${REPO}/releases/latest"
    if [ "$DOWNLOADER" = "curl" ]; then
        final_url=$(curl -fsSL -o /dev/null -w '%{url_effective}' "$latest_url" 2>/dev/null || true)
    else
        final_url=$(wget --max-redirect=5 --spider -S "$latest_url" 2>&1 | awk 'tolower($1) == "location:" {loc=$2} END {print loc}' | tr -d '\r' || true)
    fi

    tag=""
    case "$final_url" in
        */releases/tag/*)
            tag="${final_url##*/releases/tag/}"
            ;;
    esac

    if [ -z "$tag" ]; then
        err "could not determine latest release for ${REPO}; pass --version <tag> explicitly"
    fi
    printf '%s' "$tag"
}

detect_os() {
    os_raw=$(uname -s)
    case "$os_raw" in
        Linux) printf 'linux' ;;
        Darwin) printf 'macos' ;;
        *) err "unsupported OS: ${os_raw}" ;;
    esac
}

detect_arch() {
    arch_raw=$(uname -m)
    case "$arch_raw" in
        x86_64|amd64) printf 'x64' ;;
        aarch64|arm64) printf 'arm64' ;;
        *) err "unsupported architecture: ${arch_raw}" ;;
    esac
}

detect_nvidia_cuda_version() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        printf ''
        return
    fi
    nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1
}

select_cuda_version() {
    arch="$1"
    requested="$2"

    if [ "$requested" != "auto" ]; then
        case "$requested" in
            13.5|12.8)
                if [ "$arch" = "arm64" ] && [ "$requested" != "13.5" ]; then
                    err "arm64 Linux CUDA releases only support --cuda-version 13.5"
                fi
                printf '%s' "$requested"
                return
                ;;
            *)
                err "unsupported --cuda-version '${requested}' (expected: auto, 13.5, 12.8)"
                ;;
        esac
    fi

    if [ "$arch" = "arm64" ]; then
        printf '13.5'
        return
    fi

    driver_cuda=$(detect_nvidia_cuda_version)
    if [ -n "$driver_cuda" ]; then
        major="${driver_cuda%%.*}"
        minor="${driver_cuda#*.}"
        minor="${minor%%.*}"
        if [ "$major" -gt 13 ] || { [ "$major" -eq 13 ] && [ "$minor" -ge 5 ]; }; then
            printf '13.5'
            return
        fi
    fi
    printf '12.8'
}

detect_backend() {
    os="$1"
    requested="$2"

    if [ "$requested" != "auto" ]; then
        case "$requested" in
            cuda|vulkan|cpu|metal) printf '%s' "$requested" ;;
            *) err "unsupported --backend '${requested}' (expected: auto, cuda, vulkan, cpu, metal)" ;;
        esac
        return
    fi

    if [ "$os" = "macos" ]; then
        printf 'metal'
        return
    fi

    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        printf 'cuda'
        return
    fi

    if [ -e /dev/nvidiactl ]; then
        printf 'cuda'
        return
    fi

    if [ -e /dev/dri/renderD128 ] && { [ -e /usr/lib/x86_64-linux-gnu/libvulkan.so.1 ] || [ -e /usr/lib/aarch64-linux-gnu/libvulkan.so.1 ] || [ -e /usr/lib64/libvulkan.so.1 ] || [ -e /usr/lib/libvulkan.so.1 ]; }; then
        printf 'vulkan'
        return
    fi

    printf 'cpu'
}

sha256_file() {
    file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print $1}'
    else
        err "sha256sum or shasum is required for checksum verification (or pass --skip-checksum)"
    fi
}

verify_checksum() {
    sums_file="$1"
    asset_name="$2"
    asset_path="$3"

    expected=$(awk -v f="$asset_name" '$2 == f || $2 == ("*" f) { print $1; exit }' "$sums_file")
    if [ -z "$expected" ]; then
        err "checksum for ${asset_name} not found in SHA256SUMS.txt"
    fi
    actual=$(sha256_file "$asset_path")
    if [ "$actual" != "$expected" ]; then
        err "checksum mismatch for ${asset_name} (expected ${expected}, got ${actual})"
    fi
}

OS=$(detect_os)
ARCH=$(detect_arch)
RESOLVED_BACKEND=$(detect_backend "$OS" "$BACKEND")

if [ -z "$VERSION" ]; then
    VERSION=$(resolve_latest_version)
fi

ASSET=""
CUDART_ASSET=""

if [ "$OS" = "macos" ]; then
    if [ "$ARCH" != "arm64" ]; then
        err "macOS pre-built binaries are only published for Apple Silicon (arm64)"
    fi
    case "$RESOLVED_BACKEND" in
        metal|cpu) ;;
        *) err "backend '${RESOLVED_BACKEND}' is not valid on macOS (use auto or metal)" ;;
    esac
    ASSET="llama-${VERSION}-bin-macos-arm64.tar.gz"
else
    case "$RESOLVED_BACKEND" in
        cuda)
            RESOLVED_CUDA=$(select_cuda_version "$ARCH" "$CUDA_VERSION")
            ASSET="llama-${VERSION}-bin-ubuntu-cuda-${RESOLVED_CUDA}-${ARCH}.tar.gz"
            if [ "$INCLUDE_CUDART" = "1" ]; then
                CUDART_ASSET="cudart-llama-${VERSION}-bin-ubuntu-cuda-${RESOLVED_CUDA}-${ARCH}.tar.gz"
            fi
            ;;
        vulkan)
            ASSET="llama-${VERSION}-bin-ubuntu-vulkan-${ARCH}.tar.gz"
            ;;
        cpu)
            ASSET="llama-${VERSION}-bin-ubuntu-${ARCH}.tar.gz"
            ;;
        *)
            err "backend '${RESOLVED_BACKEND}' is not valid on Linux"
            ;;
    esac
fi

BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
ASSET_URL="${BASE_URL}/${ASSET}"
CUDART_URL=""
if [ -n "$CUDART_ASSET" ]; then
    CUDART_URL="${BASE_URL}/${CUDART_ASSET}"
fi

log "Repository:  ${REPO}"
log "Release:     ${VERSION}"
log "Platform:    ${OS}/${ARCH} (${RESOLVED_BACKEND})"
log "Archive:     ${ASSET_URL}"
if [ -n "$CUDART_URL" ]; then
    log "CUDA libs:   ${CUDART_URL}"
fi
log "Install dir: ${INSTALL_DIR}"
log "Bin dir:     ${BIN_DIR}"

if [ "$DRY_RUN" = "1" ]; then
    exit 0
fi

TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

log "Downloading ${ASSET}..."
download_file "$ASSET_URL" "${TMP_DIR}/${ASSET}"

if [ -n "$CUDART_ASSET" ]; then
    log "Downloading ${CUDART_ASSET}..."
    download_file "$CUDART_URL" "${TMP_DIR}/${CUDART_ASSET}"
fi

if [ "$SKIP_CHECKSUM" != "1" ]; then
    log "Verifying SHA-256 checksums..."
    download_file "${BASE_URL}/SHA256SUMS.txt" "${TMP_DIR}/SHA256SUMS.txt"
    verify_checksum "${TMP_DIR}/SHA256SUMS.txt" "$ASSET" "${TMP_DIR}/${ASSET}"
    if [ -n "$CUDART_ASSET" ]; then
        verify_checksum "${TMP_DIR}/SHA256SUMS.txt" "$CUDART_ASSET" "${TMP_DIR}/${CUDART_ASSET}"
    fi
fi

STAGE_DIR="${TMP_DIR}/stage"
mkdir -p "$STAGE_DIR"
tar -xzf "${TMP_DIR}/${ASSET}" --strip-components=1 -C "$STAGE_DIR"
if [ -n "$CUDART_ASSET" ]; then
    tar -xzf "${TMP_DIR}/${CUDART_ASSET}" --strip-components=1 -C "$STAGE_DIR"
fi

while [ "${INSTALL_DIR%/}" != "$INSTALL_DIR" ] && [ "$INSTALL_DIR" != "/" ]; do
    INSTALL_DIR="${INSTALL_DIR%/}"
done
while [ "${BIN_DIR%/}" != "$BIN_DIR" ] && [ "$BIN_DIR" != "/" ]; do
    BIN_DIR="${BIN_DIR%/}"
done

mkdir -p "$(dirname "$INSTALL_DIR")" "$BIN_DIR"
rm -rf "$INSTALL_DIR"
mv "$STAGE_DIR" "$INSTALL_DIR"

for bin in "$INSTALL_DIR"/llama "$INSTALL_DIR"/llama-*; do
    if [ -f "$bin" ] && [ -x "$bin" ]; then
        ln -sf "$bin" "${BIN_DIR}/$(basename "$bin")"
    fi
done

log ""
log "Installed fast-llama.cpp (${VERSION}) to ${INSTALL_DIR}"
log "Symlinked binaries into ${BIN_DIR}"

case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *)
        log ""
        log "Add ${BIN_DIR} to your PATH:"
        log "  export PATH=\"${BIN_DIR}:\$PATH\""
        ;;
esac
}

main "$@"
