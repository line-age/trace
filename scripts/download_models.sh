#!/usr/bin/env bash
# The OCR models of the text stage, into ./weights (or the folder given as first argument).
# The line tracer has no weights. The research folder lineage-tracing-models/weights holds the same files:
# pointing weights_dir at it works too.
#
#   ppocr_big/  PP-OCRv6 medium (quality mode, main pass)          www.modelscope.cn
#   ppocrv5/    PP-OCRv5 mobile (fast mode)                         github.com
#   doctr/      docTR DBNet-ResNet50 + PARSeq (quality mode, small sheets)   github.com
#   PP-OCRv6 small ships inside the rapidocr package.
set -euo pipefail
W="${1:-$(cd "$(dirname "$0")/.." && pwd)/weights}"
mkdir -p "$W"

fetch() {  # fetch URL DEST  (skips if present)
  local url="$1" dest="$2"
  if [[ -s "$dest" ]]; then echo "  ok $(basename "$dest")"; return; fi
  mkdir -p "$(dirname "$dest")"
  echo "  get $(basename "$dest")"
  curl -fSL -s --retry 3 -C - -o "$dest.part" "$url" && mv "$dest.part" "$dest"
}

echo "== PP-OCRv5 mobile"
B=https://media.githubusercontent.com/media/jingsongliujing/OnnxOCR/main/onnxocr/models/ppocrv5
fetch $B/det/det.onnx "$W/ppocrv5/det.onnx"
fetch $B/rec/rec.onnx "$W/ppocrv5/rec.onnx"
fetch https://raw.githubusercontent.com/jingsongliujing/OnnxOCR/main/onnxocr/models/ppocrv5/ppocrv5_dict.txt "$W/ppocrv5/ppocrv5_dict.txt"

echo "== docTR"
G=https://github.com/mindee/doctr/releases/download
fetch $G/v0.7.0/db_resnet50-79bd7d70.pt "$W/doctr/models/db_resnet50-79bd7d70.pt"
fetch $G/v0.7.0/parseq-56125471.pt "$W/doctr/models/parseq-56125471.pt"
fetch $G/v0.8.1/mobilenet_v3_small_crop_orientation-f0847a18.pt "$W/doctr/models/mobilenet_v3_small_crop_orientation-f0847a18.pt"
fetch $G/v0.8.1/mobilenet_v3_small_page_orientation-8e60325c.pt "$W/doctr/models/mobilenet_v3_small_page_orientation-8e60325c.pt"

echo "== PP-OCRv6 medium"
# needs www.modelscope.cn. Checksums are RapidOCR's (default_models.yaml, v3.10.0).
M=https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx
O="$W/ppocr_big"
fetch $M/PP-OCRv6/det/PP-OCRv6_det_medium.onnx    "$O/PP-OCRv6_det_medium.onnx"
fetch $M/PP-OCRv6/rec/PP-OCRv6_rec_medium.onnx    "$O/PP-OCRv6_rec_medium.onnx"
if command -v shasum >/dev/null; then SHA=(shasum -a 256); else SHA=(sha256sum); fi
(cd "$O" && "${SHA[@]}" -c - <<'SUMS'
92078b7355007ccfffcd4c8cd441a3afd4538904d06881b29a155e1e679907c2  PP-OCRv6_det_medium.onnx
eef444829dbbe18d7fea59a3f6eb75647518d2b3a9568d27c92e42940204894b  PP-OCRv6_rec_medium.onnx
SUMS
)
echo "models in $W"
