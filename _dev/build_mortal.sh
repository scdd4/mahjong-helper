#!/bin/bash
# A方案第二步：手动安装 Rust 工具链（绕开 rustup 网络）+ 配置 USTC crate 镜像 + 编译 libriichi
set -e
S=/home/sine/mortal-stage
PREFIX=$S/rust
mkdir -p $PREFIX

echo "[1/4] 解压 Rust 工具链..."
for f in cargo-1.88.0 rust-std-1.88.0 rustc-1.88.0; do
  tar -xf $S/${f}-x86_64-unknown-linux-gnu.tar.xz -C $S
  $S/${f}-x86_64-unknown-linux-gnu/install.sh --prefix=$PREFIX --disable-ldconfig
done
export PATH=$PREFIX/bin:$PATH
rustc --version
cargo --version

echo "[2/4] 配置 USTC crate 镜像..."
mkdir -p $HOME/.cargo
cat > $HOME/.cargo/config.toml <<'EOF'
[source.crates-io]
replace-with = 'ustc'
[source.ustc]
registry = "sparse+https://mirrors.ustc.edu.cn/crates.io-index/"
EOF
cat $HOME/.cargo/config.toml

echo "[3/4] 解压 Mortal 源码..."
cd $S
rm -rf Mortal-main
unzip -oq mortal-master.zip

echo "[4/4] 编译 libriichi (pyo3 绑定)..."
cd $S/Mortal-main
export PATH=$PREFIX/bin:$PATH
export PYO3_PYTHON=$HOME/miniconda3/envs/mortal/bin/python
[ -x "$PYO3_PYTHON" ] || export PYO3_PYTHON=$HOME/anaconda3/envs/baseline_py311/bin/python
$PYO3_PYTHON --version
cargo build --release -p libriichi 2>&1 | tail -30
echo "BUILD_DONE"
ls -la libriichi/target/release/*.so 2>/dev/null || echo NO_SO
