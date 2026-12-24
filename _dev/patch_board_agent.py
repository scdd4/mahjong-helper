"""改造 MortalBatchAgent：当引擎 needs_board=True 时，把完整 BoardState 克隆作为第5参数传给 react_batch。

与 needs_state（传 PlayerState）并存，互不影响。
需要在 set_scene 时拿到 board 引用——但 BatchAgent trait 的 set_scene 只传 PlayerState，
不传 board。因此改为：在 Game::poll 中，当 agent 声明 needs_board 时，
额外调用 agent.set_board(board.clone())。

简化方案：直接在 Game 结构中，poll 时把 board 克隆缓存到 agent。
这里采用最小改动：给 BatchAgent trait 加默认方法 set_board(&mut self, board: BoardState)，
在 game.rs 的 poll 中调用。
"""
import io

DEFS = "/home/sine/mortal-stage/Mortal-main/libriichi/src/agent/defs.rs"
GAME = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/game.rs"
MORTAL = "/home/sine/mortal-stage/Mortal-main/libriichi/src/agent/mortal.rs"

# 1) defs.rs: BatchAgent trait 加 set_board 默认方法
s = io.open(DEFS, encoding="utf-8").read()
orig = s
old = """    fn get_reaction(
        &mut self,
        index: usize,
        log: &[EventExt],
        state: &PlayerState,
        invisible_state: Option<InvisibleState>,
    ) -> Result<EventExt>;"""
new = """    fn get_reaction(
        &mut self,
        index: usize,
        log: &[EventExt],
        state: &PlayerState,
        invisible_state: Option<InvisibleState>,
    ) -> Result<EventExt>;

    /// Optional: receive a clone of the full board state at each decision point.
    /// Only used by engines that declare `needs_board = true`.
    fn set_board(&mut self, board: crate::arena::BoardState) -> Result<()> {
        let _ = board;
        Ok(())
    }"""
assert old in s, "defs get_reaction not found"
s = s.replace(old, new, 1)
assert s != orig
io.open(DEFS, "w", encoding="utf-8").write(s)
print("PATCHED defs.rs")

# 2) game.rs: 在 Poll::InGame 分支调用 set_board
s = io.open(GAME, encoding="utf-8").read()
orig = s
old = """                    agents[idx.agent_idx].set_scene(
                        idx.player_id_idx,
                        ctx.log,
                        state,
                        invisible_state,
                    )?;"""
new = """                    agents[idx.agent_idx].set_scene(
                        idx.player_id_idx,
                        ctx.log,
                        state,
                        invisible_state,
                    )?;
                    agents[idx.agent_idx].set_board(self.board.clone())?;"""
assert old in s, "game set_scene not found"
s = s.replace(old, new, 1)
assert s != orig
io.open(GAME, "w", encoding="utf-8").write(s)
print("PATCHED game.rs")

# 3) mortal.rs: 加 needs_board 字段 + board_clone 缓存 + 第5参数
s = io.open(MORTAL, encoding="utf-8").read()
orig = s

# 3a) 字段
old = """    needs_state: bool,
    name: String,"""
new = """    needs_state: bool,
    needs_board: bool,
    name: String,"""
assert old in s, "mortal needs_state field not found"
s = s.replace(old, new, 1)

# 3b) SyncFields 加 board_clone
old = """    state_clones: Vec<Option<PlayerState>>,
}"""
new = """    state_clones: Vec<Option<PlayerState>>,
    board_clone: Option<crate::arena::BoardState>,
}"""
assert old in s, "SyncFields state_clones not found"
s = s.replace(old, new, 1)

# 3c) new() tuple
old = """        let (name, is_oracle, version, enable_quick_eval, enable_rule_based_agari_guard, needs_state) =
            Python::with_gil(|py| {"""
new = """        let (name, is_oracle, version, enable_quick_eval, enable_rule_based_agari_guard, needs_state, needs_board) =
            Python::with_gil(|py| {"""
assert old in s, "new tuple not found"
s = s.replace(old, new, 1)

old = """                let needs_state = obj
                    .getattr("needs_state")
                    .and_then(|v| v.extract::<bool>())
                    .unwrap_or(false);
                Ok((
                    name,
                    is_oracle,
                    version,
                    enable_quick_eval,
                    enable_rule_based_agari_guard,
                    needs_state,
                ))"""
new = """                let needs_state = obj
                    .getattr("needs_state")
                    .and_then(|v| v.extract::<bool>())
                    .unwrap_or(false);
                let needs_board = obj
                    .getattr("needs_board")
                    .and_then(|v| v.extract::<bool>())
                    .unwrap_or(false);
                Ok((
                    name,
                    is_oracle,
                    version,
                    enable_quick_eval,
                    enable_rule_based_agari_guard,
                    needs_state,
                    needs_board,
                ))"""
assert old in s, "new getattr not found"
s = s.replace(old, new, 1)

# 3d) SyncFields init
old = """            state_clones: vec![],
        }));"""
new = """            state_clones: vec![],
            board_clone: None,
        }));"""
assert old in s, "SyncFields init not found"
s = s.replace(old, new, 1)

# 3e) Self 构造
old = """            enable_rule_based_agari_guard,
            needs_state,
            name,"""
new = """            enable_rule_based_agari_guard,
            needs_state,
            needs_board,
            name,"""
assert old in s, "Self construct not found"
s = s.replace(old, new, 1)

# 3f) set_board 方法实现（在 impl BatchAgent for MortalBatchAgent 内）
old = """    fn set_scene(
        &mut self,
        index: usize,"""
new = """    fn set_board(&mut self, board: crate::arena::BoardState) -> Result<()> {
        if self.needs_board {
            self.sync_fields.lock().board_clone = Some(board);
        }
        Ok(())
    }

    fn set_scene(
        &mut self,
        index: usize,"""
assert old in s, "set_scene impl not found"
s = s.replace(old, new, 1)

# 3g) evaluate 第5参数
old = """            let result = if self.needs_state {
                self.engine
                    .bind_borrowed(py)
                    .call_method1(
                        intern!(py, "react_batch"),
                        (states, masks, invisible_states, py_states),
                    )
            } else {
                self.engine
                    .bind_borrowed(py)
                    .call_method1(intern!(py, "react_batch"), (states, masks, invisible_states))
            };"""
new = """            let board_py = if self.needs_board {
                match sync_fields.board_clone.take() {
                    Some(b) => Py::new(py, b).map(|x| x.unbind())?,
                    None => py.None(),
                }
            } else {
                py.None()
            };

            let result = if self.needs_state || self.needs_board {
                self.engine
                    .bind_borrowed(py)
                    .call_method1(
                        intern!(py, "react_batch"),
                        (states, masks, invisible_states, py_states, board_py),
                    )
            } else {
                self.engine
                    .bind_borrowed(py)
                    .call_method1(intern!(py, "react_batch"), (states, masks, invisible_states))
            };"""
assert old in s, "evaluate result not found"
s = s.replace(old, new, 1)

assert s != orig
io.open(MORTAL, "w", encoding="utf-8").write(s)
print("PATCHED mortal.rs", len(orig), "->", len(s))
