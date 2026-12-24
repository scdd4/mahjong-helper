"""修复编译错误：board_py 用 Option<BoardState> 自动转换；解构加 board_clone: _。"""
import io

P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/agent/mortal.rs"
s = io.open(P, encoding="utf-8").read()
orig = s

old = '''            let board_py = if self.needs_board {
                match sync_fields.board_clone.take() {
                    Some(b) => Py::new(py, b).map(|x| x.unbind())?,
                    None => py.None(),
                }
            } else {
                py.None()
            };'''
new = '''            let board_py: Option<crate::arena::BoardState> = if self.needs_board {
                sync_fields.board_clone.take()
            } else {
                None
            };'''
assert old in s, "board_py block not found"
s = s.replace(old, new, 1)

old = '''                state_clones,
            } = &mut *sync_fields.lock();'''
new = '''                state_clones,
                board_clone: _,
            } = &mut *sync_fields.lock();'''
assert old in s, "SyncFields destructure not found"
s = s.replace(old, new, 1)

assert s != orig
io.open(P, "w", encoding="utf-8").write(s)
print("FIXED", len(orig), "->", len(s))
