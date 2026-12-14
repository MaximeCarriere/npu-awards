#!/bin/sh
# Unitree's G1 model (MuJoCo) and its released walking AI, from unitree_rl_gym (BSD-3), at the commit we used.
set -e
cd "$(dirname "$0")/.."
D=third_party/unitree_rl_gym
COMMIT=276801e46c5d433564f24658bac64f254b7d2d4b
if [ ! -d "$D/.git" ]; then
  git clone --filter=blob:none --no-checkout https://github.com/unitreerobotics/unitree_rl_gym.git "$D"
  git -C "$D" sparse-checkout set resources/robots/g1_description deploy/pre_train/g1
fi
git -C "$D" checkout -q "$COMMIT"
echo "unitree_rl_gym at $COMMIT in $D"
