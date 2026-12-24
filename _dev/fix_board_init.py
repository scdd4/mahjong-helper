"""为 BoardState pymethods 添加 init_from_seed（原方法在 impl Board 上）。"""
import io

P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/board.rs"
s = io.open(P, encoding="utf-8").read()
orig = s

old = '''    #[pyo3(name = "clone_state")]
    fn clone_state_py(&self) -> BoardState {
        self.clone()
    }'''
new = '''    #[pyo3(name = "init_from_seed")]
    fn init_from_seed_py(&mut self, nonce: u64, key: u64) {
        let mut board = Board {
            kyoku: self.board.kyoku,
            honba: self.board.honba,
            kyotaku: self.board.kyotaku,
            scores: self.board.scores,
            ..Default::default()
        };
        board.init_from_seed((nonce, key));
        *self = board.into_state();
    }

    #[pyo3(name = "clone_state")]
    fn clone_state_py(&self) -> BoardState {
        self.clone()
    }'''
assert old in s, "clone_state_py not found"
s = s.replace(old, new, 1)
assert s != orig
io.open(P, "w", encoding="utf-8").write(s)
print("FIXED", len(orig), "->", len(s))
