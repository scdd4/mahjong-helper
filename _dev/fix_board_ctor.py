"""为 BoardState 添加 #[new] 构造器。"""
import io

P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/board.rs"
s = io.open(P, encoding="utf-8").read()
orig = s

old = '''#[pyo3::pymethods]
impl BoardState {
    #[pyo3(name = "clone_state")]'''
new = '''#[pyo3::pymethods]
impl BoardState {
    #[new]
    fn new_py() -> BoardState {
        BoardState::default()
    }

    #[pyo3(name = "clone_state")]'''
assert old in s, "pymethods block not found"
s = s.replace(old, new, 1)
assert s != orig
io.open(P, "w", encoding="utf-8").write(s)
print("FIXED", len(orig), "->", len(s))
