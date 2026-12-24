#!/bin/bash
export RUSTUP_DIST_SERVER=https://rsproxy.cn/rustup
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
/home/sine/mortal-stage/rustup-init -y --default-toolchain 1.85.0 --profile minimal --no-modify-path > /home/sine/mortal-stage/rust-install.log 2>&1
source $HOME/.cargo/env 2>/dev/null
rustc --version
cargo --version
