#!/bin/sh
# A work folder with what every compile script reads: the packed step as g1_2d.onnx and the calibration inputs.
set -e
cd "$(dirname "$0")/.."
W=${1:-work}
mkdir -p "$W"
cp robot/g1_packed.onnx "$W/g1_2d.onnx"
cp robot/calib_g1.npy "$W/calib_g1.npy"
echo "ready: $W"
