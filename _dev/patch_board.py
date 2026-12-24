"""改造 libriichi：暴露 BoardState 给 Python，支持完整对局状态克隆与推进。

范式级方向基础设施：Python 引擎在决策点克隆完整对局状态，
模拟候选动作后的局面，用价值网络评估叶节点（AlphaZero 式多步搜索）。

改动：
1. Board / BoardState 加 Clone
2. BoardState struct 加 #[pyclass]
3. 新增 #[pymethods] impl BoardState 块（clone_state/poll_json/player_states/scores/can_act_players/encode_obs）
4. arena/mod.rs 注册 BoardState
"""
import io

SRC = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/board.rs"
MOD = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/mod.rs"

s = io.open(SRC, encoding="utf-8").read()
orig = s

# 1) Board derive Clone
old = "#[derive(Debug, Default)]\npub struct Board {"
new = "#[derive(Debug, Default, Clone)]\npub struct Board {"
assert old in s, "board derive not found"
s = s.replace(old, new, 1)

# 2) BoardState derive Clone + pyclass
old = "#[derive(Derivative)]\n#[derivative(Default)]\npub struct BoardState {"
new = "#[derive(Derivative, Clone)]\n#[pyo3::pyclass]\n#[derivative(Default)]\npub struct BoardState {"
assert old in s, "boardstate derive not found"
s = s.replace(old, new, 1)

# 3) 在 impl BoardState 之前插入独立 #[pymethods] 块
marker = "impl BoardState {\n"
assert marker in s, "impl BoardState not found"
pymethods = '''#[pyo3::pymethods]
impl BoardState {
    #[pyo3(name = "clone_state")]
    fn clone_state_py(&self) -> BoardState {
        self.clone()
    }

    #[pyo3(name = "poll_json")]
    fn poll_json_py(&mut self, reactions: Vec<String>) -> pyo3::PyResult<String> {
        let parsed: std::result::Result<Vec<EventExt>, _> = reactions
            .iter()
            .map(|r| serde_json::from_str::<EventExt>(r))
            .collect();
        let parsed = parsed.map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("invalid event json: {}", e))
        })?;
        let arr: [EventExt; 4] = parsed
            .try_into()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("expected 4 reactions"))?;
        let poll = self.poll(arr).map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("poll failed: {}", e))
        })?;
        Ok(match poll {
            Poll::InGame => "InGame".to_string(),
            Poll::End => "End".to_string(),
        })
    }

    #[pyo3(name = "player_states")]
    fn player_states_py(&self) -> Vec<PlayerState> {
        self.player_states.to_vec()
    }

    #[pyo3(name = "scores")]
    fn scores_py(&self) -> [i32; 4] {
        self.board.scores
    }

    #[pyo3(name = "can_act_players")]
    fn can_act_players_py(&self) -> Vec<u8> {
        (0..4u8)
            .filter(|&i| self.player_states[i as usize].last_cans().can_act())
            .collect()
    }

    #[pyo3(name = "encode_obs")]
    fn encode_obs_py(&self, player_id: u8, version: u32) -> (Array2<f32>, Array1<bool>) {
        self.player_states[player_id as usize].encode_obs(version, false)
    }
}

'''
s = s.replace(marker, pymethods + marker, 1)

assert s != orig
io.open(SRC, "w", encoding="utf-8").write(s)
print("PATCHED board.rs", len(orig), "->", len(s))

# 4) arena/mod.rs 注册 BoardState
m = io.open(MOD, encoding="utf-8").read()
orig_m = m
old = "pub use board::Board;"
new = "pub use board::{Board, BoardState};"
assert old in m, "arena mod pub use not found"
m = m.replace(old, new, 1)
old = "    m.add_class::<OneVsThree>()?;"
new = "    m.add_class::<BoardState>()?;\n    m.add_class::<OneVsThree>()?;"
assert old in m, "arena mod add_class not found"
m = m.replace(old, new, 1)
assert m != orig_m
io.open(MOD, "w", encoding="utf-8").write(m)
print("PATCHED arena/mod.rs", len(orig_m), "->", len(m))
