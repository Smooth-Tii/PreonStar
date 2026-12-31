#!/bin/sh
set -e

REPO="Ninnix96/Qwen3.6-35B-A3B-gguf"
KAT_REPO="Ninnix96/KAT-Coder-V2.5-Dev-gguf"
DENSE_REPO="unsloth/Qwen3.8-27B-GGUF"
SWIFT_REPO="ukisai/Swift-Qwen3.8-27B-GGUF"
VISION_REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
Q2_FILE="Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf"
Q2_Q4_FILE="Qwen3.6-35B-A3B-Layers34-39Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-Q8Rest-imatrix.gguf"
MTP_FILE="Qwen3.6-35B-A3B-MTP-Q4K-Q8_0-F32.gguf"
KAT_FILE="KAT-Coder-V2.5-Dev-IQ2XXS-w2Q2K-AProjQ8-SExpQ8-OutQ8-imatrix.gguf"
DENSE_FILE="Qwen3.8-27B-UD-IQ3_S.gguf"
SWIFT_FILE="Swift-Qwen3.8-27B-IQ4_XS.gguf"
SWIFT_FAST_FILE="Swift-Qwen3.8-27B-IQ3_XXS.gguf"
VISION_REMOTE="mmproj-F16.gguf"
VISION_FILE="Qwen3.6-35B-A3B-mmproj-F16.gguf"
DENSE_VISION_FILE="Qwen3.8-27B-mmproj-F16.gguf"

QWEN4_BCQ_REPO="Trecto/Qwen4-35B-A3B-BCQ-M"
QWEN4_BCQ_UNBOUND_REPO="Trecto/Qwen4-35B-A3B-Unbound-BCQ"
QWEN4_BCQ_SWIFT_REPO="Trecto/Swift-Qwen4-35B-A3B-BCQ"
QWEN4_BCQ_THINKINGCAP_REPO="Trecto/ThinkingCap-Qwen4-35B-A3B-BCQ"
QWEN4_BCQ_FABLE_REPO="Trecto/Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ"
INKLING2_BCQ_REPO="Trecto/Inkling-2-Mini-BCQ"
MUSE_GLIMMER_BCQ_REPO="Trecto/Muse-Glimmer-1.5-30B-BCQ"
INKLING2_MINIPLUS_R2_REPO="Trecto/Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF"

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT_DIR=${P36_GGUF_DIR:-"$ROOT/gguf"}
case "$OUT_DIR" in
    /*) ;;
    *) OUT_DIR="$ROOT/$OUT_DIR" ;;
esac
TOKEN=${HF_TOKEN:-}

usage() {
    cat <<EOF
PreonStar / QuarkStar model downloader

Usage:
  ./scripts/download_model.sh <target> [--token TOKEN] [--dry-run]

Flagship BCQ & Inkling-2 Targets (directory download via hf / huggingface-cli):
  qwen4-bcq
       Qwen4-35B-A3B-BCQ-M (BCQ v4) from $QWEN4_BCQ_REPO,
       about 12.43 GiB GPU weights + 10.13 GiB mmap'd ple_ngram.bin + optional MTP/vision.
       Needs PreonStar v2026.12.30 or newer and Vulkan (--cuda needs a v3 pack).

  qwen4-bcq-unbound
       Qwen4-35B-A3B-Unbound-BCQ (v3.0) from $QWEN4_BCQ_UNBOUND_REPO.

  qwen4-bcq-swift
       Swift-Qwen4-35B-A3B-BCQ (v3.0) from $QWEN4_BCQ_SWIFT_REPO.

  qwen4-bcq-thinkingcap
       ThinkingCap-Qwen4-35B-A3B-BCQ (v3.0) from $QWEN4_BCQ_THINKINGCAP_REPO.

  qwen4-bcq-fable
       Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ (v3.0) from
       $QWEN4_BCQ_FABLE_REPO.

  inkling2-bcq
       Inkling-2-Mini-BCQ (with Adaptive-Harmonic Orbit-2 sidecar) from
       $INKLING2_BCQ_REPO, about 11.63 GiB GPU-resident.

  muse-glimmer-bcq
       Muse-Glimmer-1.5-30B-BCQ (text only) from $MUSE_GLIMMER_BCQ_REPO,
       about 11.07 GiB GPU-resident.

  inkling2-miniplus-r2
       Inkling-2-Mini MiniPlus-R2 GGUF from $INKLING2_MINIPLUS_R2_REPO,
       about 12.39 GiB weights (~128K safe ctx with default Q4_1 KV).

Legacy GGUF Targets (single-file curl download):
  q2-imatrix
       q2-imatrix quant from $REPO, about 10 GB on disk.
       Routed MoE experts use IQ2_XXS for gate/up and Q2_K for down.
       The rest of the tensors are left at higher precision. This model
       fits a BC-250 with 16 GB of unified GDDR6 fully resident.

  q2-q4-imatrix
       Mixed quant: same as q2-imatrix but the last 6 layers (34..39) use
       Q4_K routed experts. About 13 GB on disk, higher quality inference.
       On a 16 GB BC-250 run it with --ssd-streaming to keep memory free.

  kat-coder
       KAT-Coder V2.5 Dev IQ2_XXS imatrix quant from $KAT_REPO,
       about 11 GB on disk.

  27b
       Dense Qwen3.8 27B Dynamic 3.0 IQ3_S quant from $DENSE_REPO.

  swift
       Swift-Qwen3.8-27B IQ4_XS quant from $SWIFT_REPO. This is the
       highest-quality Swift tier supported by the bounded-memory BC-250
       profile.

  swift-iq3
       Swift-Qwen3.8-27B IQ3_XXS quant from $SWIFT_REPO. This is the
       recommended faster Swift tier for the BC-250.

  qwen36-vision
       Qwen3.6 35B A3B F16 vision projector from $VISION_REPO.
       It is downloaded as $VISION_FILE and does not update ./p36moe.gguf.

  qwen38-vision
       Qwen3.8 27B F16 vision projector from $DENSE_REPO.
       It is downloaded as $DENSE_VISION_FILE and does not update ./p36moe.gguf.

  mtp  Optional speculative decoding component for either main-model target.
       It must be enabled explicitly with --mtp when starting a runtime.

Options:
  --token TOKEN  Hugging Face token. Otherwise HF_TOKEN or the local HF
                 token cache is used if present. The main repository is
                 public, so a token is usually not required.
  --dry-run      Print the download action and destination without running
                 network transfers or creating files.
  -h, --help     Show this help.

Environment:
  P36_GGUF_DIR   Directory used for downloaded models.
                 Default: ./gguf

After a legacy GGUF main-model download the script updates the legacy link:
  ./p36moe.gguf -> <download directory>/<selected model>

Single-file downloads with a published size and SHA-256 are checked before use,
including existing downloads. A mismatch stops the script and keeps the file
for inspection; move it aside before retrying. Targets without a published
hash print a warning and are not verified. Requires sha256sum or shasum.
Flagship directory downloads use 'hf' (or 'huggingface-cli') from huggingface_hub.

Examples:
  ./scripts/download_model.sh qwen4-bcq
  ./p36 -m $OUT_DIR/Qwen4-35B-A3B-BCQ-M --mtp-draft 5 --mtp-margin 1.0

  ./scripts/download_model.sh q2-imatrix
  ./p36 -p "Hello"
  ./p36-server --ctx 32768

Select q2-q4-imatrix explicitly:
  ./p36 -m $OUT_DIR/$Q2_Q4_FILE --ssd-streaming -p "Hello"

After downloading mtp, enable it explicitly, for example:
  ./p36 --mtp <download directory>/$MTP_FILE --mtp-draft 2

EOF
}

if [ $# -eq 0 ]; then
    usage
    exit 1
fi

MODEL=$1
shift
LINK_MODEL=1
HF_DIR_MODE=0
DRY_RUN=0
MODEL_REPO=$REPO
MODEL_REMOTE=
MODEL_REV=
MODEL_DIR=
MODEL_EXCLUDE=

case "$MODEL" in
    qwen4-bcq)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$QWEN4_BCQ_REPO
        MODEL_REV="v4"
        MODEL_DIR="Qwen4-35B-A3B-BCQ-M"
        ;;
    qwen4-bcq-unbound)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$QWEN4_BCQ_UNBOUND_REPO
        MODEL_REV="v3.0"
        MODEL_DIR="Qwen4-35B-A3B-Unbound-BCQ"
        ;;
    qwen4-bcq-swift)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$QWEN4_BCQ_SWIFT_REPO
        MODEL_REV="v3.0"
        MODEL_DIR="Swift-Qwen4-35B-A3B-BCQ"
        ;;
    qwen4-bcq-thinkingcap)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$QWEN4_BCQ_THINKINGCAP_REPO
        MODEL_REV="v3.0"
        MODEL_DIR="ThinkingCap-Qwen4-35B-A3B-BCQ"
        ;;
    qwen4-bcq-fable)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$QWEN4_BCQ_FABLE_REPO
        MODEL_REV="v3.0"
        MODEL_DIR="Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ"
        ;;
    inkling2-bcq)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$INKLING2_BCQ_REPO
        MODEL_DIR="Inkling-2-Mini-BCQ"
        ;;
    muse-glimmer-bcq)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$MUSE_GLIMMER_BCQ_REPO
        MODEL_DIR="Muse-Glimmer-1.5-30B-BCQ"
        ;;
    inkling2-miniplus-r2)
        HF_DIR_MODE=1
        LINK_MODEL=0
        MODEL_REPO=$INKLING2_MINIPLUS_R2_REPO
        MODEL_DIR="Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF"
        ;;
    q2-imatrix) MODEL_FILE=$Q2_FILE ;;
    q2-q4-imatrix) MODEL_FILE=$Q2_Q4_FILE ;;
    kat-coder) MODEL_REPO=$KAT_REPO; MODEL_FILE=$KAT_FILE ;;
    27b) MODEL_REPO=$DENSE_REPO; MODEL_FILE=$DENSE_FILE ;;
    swift) MODEL_REPO=$SWIFT_REPO; MODEL_FILE=$SWIFT_FILE ;;
    swift-iq3) MODEL_REPO=$SWIFT_REPO; MODEL_FILE=$SWIFT_FAST_FILE ;;
    qwen36-vision)
        MODEL_REPO=$VISION_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$VISION_FILE
        LINK_MODEL=0
        ;;
    qwen38-vision)
        MODEL_REPO=$DENSE_REPO
        MODEL_REMOTE=$VISION_REMOTE
        MODEL_FILE=$DENSE_VISION_FILE
        LINK_MODEL=0
        ;;
    mtp) MODEL_FILE=$MTP_FILE; LINK_MODEL=0 ;;
    -h|--help|help)
        if [ "$#" -ne 0 ]; then
            echo "Unknown option: $1" >&2
            exit 1
        fi
        usage
        exit 0
        ;;
    *)
        echo "Unknown model: $MODEL" >&2
        echo >&2
        usage >&2
        exit 1
        ;;
esac

while [ $# -gt 0 ]; do
    case "$1" in
        --token)
            shift
            if [ $# -eq 0 ]; then
                echo "Missing value after --token" >&2
                exit 1
            fi
            TOKEN=$1
            ;;
        --token=*)
            TOKEN=${1#--token=}
            if [ -z "$TOKEN" ]; then
                echo "Missing value after --token" >&2
                exit 1
            fi
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
    shift
done

if [ -z "$MODEL_REMOTE" ] && [ "$HF_DIR_MODE" -eq 0 ]; then
    MODEL_REMOTE=$MODEL_FILE
fi

if [ -z "$TOKEN" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
    TOKEN=$(cat "$HOME/.cache/huggingface/token")
fi

if [ "$HF_DIR_MODE" -eq 1 ]; then
    dest="$OUT_DIR/$MODEL_DIR"
    # Optional 20.27 GiB table for bcq.q8_0.json; bcq.json uses the q4 ple_ngram.bin.
    case "$MODEL" in qwen4-bcq*) MODEL_EXCLUDE="ple/ple_ngram_q8_0.gguf" ;; esac
    HF_CLI=
    if command -v hf >/dev/null 2>&1; then
        HF_CLI="hf"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        HF_CLI="huggingface-cli"
    fi

    if [ "$DRY_RUN" -eq 1 ]; then
        preview_cli=${HF_CLI:-hf}
        printf '[dry-run] Would run: %s download %s' "$preview_cli" "$MODEL_REPO"
        if [ -n "$MODEL_REV" ]; then
            printf ' --revision %s' "$MODEL_REV"
        fi
        printf ' --local-dir %s' "$dest"
        if [ -n "$MODEL_EXCLUDE" ]; then
            printf ' --exclude %s' "$MODEL_EXCLUDE"
        fi
        if [ -n "$TOKEN" ]; then
            printf ' --token ***'
        fi
        printf '\n'
        echo "[dry-run] Destination: $dest"
        if [ -z "$HF_CLI" ]; then
            echo "[dry-run] Note: neither 'hf' nor 'huggingface-cli' is currently installed (pip install -U huggingface_hub)."
        fi
        exit 0
    fi

    if [ -z "$HF_CLI" ]; then
        echo "Directory download for '$MODEL' ($MODEL_REPO) requires 'hf' or 'huggingface-cli'." >&2
        echo "Install the Hugging Face CLI with:" >&2
        echo "  pip install -U huggingface_hub" >&2
        echo "Or download manually:" >&2
        echo "  hf download $MODEL_REPO${MODEL_REV:+ --revision $MODEL_REV}${MODEL_EXCLUDE:+ --exclude $MODEL_EXCLUDE} --local-dir \"$dest\"" >&2
        exit 1
    fi

    mkdir -p "$dest"
    echo "Downloading $MODEL_REPO${MODEL_REV:+ (revision $MODEL_REV)} into $dest"
    set -- download "$MODEL_REPO" --local-dir "$dest"
    if [ -n "$MODEL_REV" ]; then
        set -- "$@" --revision "$MODEL_REV"
    fi
    if [ -n "$MODEL_EXCLUDE" ]; then
        set -- "$@" --exclude "$MODEL_EXCLUDE"
    fi
    if [ -n "$TOKEN" ]; then
        set -- "$@" --token "$TOKEN"
    fi
    "$HF_CLI" "$@"

    case "$MODEL" in
        qwen4-bcq*)
            echo
            echo "Note: Qwen4 BCQ packs use the 10.13 GiB q4 PLE n-gram table (ple_ngram.bin,"
            echo "mmap'd from disk) alongside the model directory, plus optional MTP and vision"
            echo "files (e.g. mmproj-Qwen4-35B-A3B-Q8_0.gguf) when present."
            echo "The optional Q8_0 PLE table (20.27 GiB) was not downloaded. To get it:"
            echo "  hf download $MODEL_REPO $MODEL_EXCLUDE${MODEL_REV:+ --revision $MODEL_REV} --local-dir \"$dest\""
            echo "Run with:"
            echo "  ./p36 -m $dest --mtp-draft 5 --mtp-margin 1.0"
            ;;
        inkling2-bcq|muse-glimmer-bcq)
            echo
            echo "Run with:"
            echo "  ./p36 -m $dest"
            ;;
        inkling2-miniplus-r2)
            echo
            echo "Run with the downloaded GGUF inside $dest, for example:"
            echo "  ./p36 -m $dest/<file>.gguf"
            ;;
    esac
    echo
    echo "Done."
    exit 0
fi

if [ "$DRY_RUN" -eq 1 ]; then
    echo "[dry-run] Would download: https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_REMOTE -> $OUT_DIR/$MODEL_FILE"
    if [ "$LINK_MODEL" -eq 1 ]; then
        echo "[dry-run] Would link: ./p36moe.gguf -> $OUT_DIR/$MODEL_FILE"
    fi
    exit 0
fi

if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
    echo "Download verification requires sha256sum or shasum." >&2
    exit 1
fi

# Sizes and SHA-256 hashes from the Hugging Face LFS metadata. Only files
# whose published identity is known here are listed; the others are not
# verified (see verify_download).
artifact_identity() {
    expected_bytes=
    expected_sha=
    case "$1" in
        "$DENSE_FILE")
            expected_bytes=12040883104
            expected_sha=d847e2c1e4aa276e4b7b8e9ad7628050e61e165d49ab995407bc36677a6f3864
            ;;
        "$VISION_FILE")
            expected_bytes=899283680
            expected_sha=8971ee4f331ff0a4c609374f32984b3d4e6dc086c0aa35f1d637fad1829e887f
            ;;
        "$DENSE_VISION_FILE")
            expected_bytes=927607488
            expected_sha=cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e
            ;;
    esac
}

verify_download() {
    artifact_identity "$1"
    if [ -z "$expected_sha" ]; then
        if [ ! -s "$2" ]; then
            echo "Empty file: $2. Move it aside and retry." >&2
            exit 1
        fi
        echo "Warning: no published SHA-256 for $1; not verified: $2" >&2
        return
    fi
    if [ "$(wc -c < "$2")" -ne "$expected_bytes" ]; then
        echo "Incorrect file size: $2. Move the file aside and retry." >&2
        exit 1
    fi
    echo "Verifying SHA-256: $2"
    if command -v sha256sum >/dev/null 2>&1; then
        actual_sha=$(sha256sum < "$2")
    else
        actual_sha=$(shasum -a 256 < "$2")
    fi
    actual_sha=${actual_sha%% *}
    if [ "$actual_sha" != "$expected_sha" ]; then
        echo "Checksum mismatch: $2. Move the file aside and retry; it was not accepted." >&2
        exit 1
    fi
}

download_one() {
    repo=$1
    remote=$2
    file=$3
    out="$OUT_DIR/$file"
    part="$out.part"
    aria2_part="$out.aria2"
    url="https://huggingface.co/$repo/resolve/main/$remote"

    mkdir -p "$OUT_DIR"

    # Refuse to interleave with a half-done aria2 download. The user
    # probably wanted that one to finish, not a parallel curl.
    if [ -e "$aria2_part" ]; then
        echo "Found incomplete aria2 download sidecar: $aria2_part" >&2
        echo "Finish or remove that partial download before using this curl downloader." >&2
        exit 1
    fi

    if [ -e "$out" ]; then
        verify_download "$file" "$out"
        echo "Already downloaded: $out"
        return
    fi

    echo "Downloading $remote as $file"
    echo "from https://huggingface.co/$repo"
    echo "If the download stops, run the same command again to resume it."

    if [ -n "$TOKEN" ]; then
        curl -fL --progress-meter -C - -H "Authorization: Bearer $TOKEN" -o "$part" "$url"
    else
        curl -fL --progress-meter -C - -o "$part" "$url"
    fi

    verify_download "$file" "$part"
    mv "$part" "$out"
}

download_one "$MODEL_REPO" "$MODEL_REMOTE" "$MODEL_FILE"

if [ "$MODEL" = "mtp" ]; then
    echo
    echo "MTP is an optional component for q2-imatrix."
    echo "Enable it explicitly, for example:"
    echo "  ./p36 --mtp $OUT_DIR/$MTP_FILE --mtp-draft 2"
elif [ "$MODEL" = "qwen36-vision" ]; then
    echo
    echo "Vision projector downloaded. Use it with the standard model:"
    echo "  ./p36 --vision $OUT_DIR/$VISION_FILE"
elif [ "$MODEL" = "qwen38-vision" ]; then
    echo
    echo "Vision projector downloaded. Use it with the dense model:"
    echo "  ./p36 -m $OUT_DIR/$DENSE_FILE --vision $OUT_DIR/$DENSE_VISION_FILE"
elif [ "$LINK_MODEL" -eq 1 ]; then
    cd "$ROOT"
    ln -sfn "$OUT_DIR/$MODEL_FILE" p36moe.gguf
    echo "Linked ./p36moe.gguf -> $OUT_DIR/$MODEL_FILE"
fi

echo
echo "Done."
