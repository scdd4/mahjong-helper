"""改造 libriichi/src/agent/mortal.rs：让 Python 引擎可选接收游戏状态克隆。
仅当引擎有 needs_state=True 属性时传第4参数，现有引擎不受影响。
"""
import io, sys

P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/agent/mortal.rs"
s = io.open(P, encoding="utf-8").read()
orig = s

# 1) SyncFields 加 state_clones
old = """struct SyncFields {
    states: Vec<Array2<f32>>,
    invisible_states: Vec<Array2<f32>>,
    masks: Vec<Array1<bool>>,
    action_idxs: Vec<usize>,
    kan_action_idxs: Vec<Option<usize>>,
}"""
new = """struct SyncFields {
    states: Vec<Array2<f32>>,
    invisible_states: Vec<Array2<f32>>,
    masks: Vec<Array1<bool>>,
    action_idxs: Vec<usize>,
    kan_action_idxs: Vec<Option<usize>>,
    state_clones: Vec<Option<PlayerState>>,
}"""
assert old in s, "patch1 SyncFields not found"
s = s.replace(old, new, 1)

# 2) MortalBatchAgent 加 needs_state 字段
old = """    enable_rule_based_agari_guard: bool,
    name: String,
    player_ids: Vec<u8>,"""
new = """    enable_rule_based_agari_guard: bool,
    needs_state: bool,
    name: String,
    player_ids: Vec<u8>,"""
assert old in s, "patch2 field not found"
s = s.replace(old, new, 1)

# 3) new() 读取 needs_state 属性
old = """        let (name, is_oracle, version, enable_quick_eval, enable_rule_based_agari_guard) =
            Python::with_gil(|py| {"""
new = """        let (name, is_oracle, version, enable_quick_eval, enable_rule_based_agari_guard, needs_state) =
            Python::with_gil(|py| {"""
assert old in s, "patch3 tuple not found"
s = s.replace(old, new, 1)

old = """                let enable_rule_based_agari_guard =
                    obj.getattr("enable_rule_based_agari_guard")?.extract()?;
                Ok((
                    name,
                    is_oracle,
                    version,
                    enable_quick_eval,
                    enable_rule_based_agari_guard,
                ))"""
new = """                let enable_rule_based_agari_guard =
                    obj.getattr("enable_rule_based_agari_guard")?.extract()?;
                let needs_state = obj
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
assert old in s, "patch4 getattr not found"
s = s.replace(old, new, 1)

# 4) sync_fields 初始化
old = """            action_idxs: vec![0; size],
            kan_action_idxs: vec![None; size],
        }));"""
new = """            action_idxs: vec![0; size],
            kan_action_idxs: vec![None; size],
            state_clones: vec![],
        }));"""
assert old in s, "patch5 init not found"
s = s.replace(old, new, 1)

# 5) Self 构造
old = """            enable_quick_eval,
            enable_rule_based_agari_guard,
            name,
            player_ids: player_ids.to_vec(),"""
new = """            enable_quick_eval,
            enable_rule_based_agari_guard,
            needs_state,
            name,
            player_ids: player_ids.to_vec(),"""
assert old in s, "patch6 construct not found"
s = s.replace(old, new, 1)

# 6) set_scene rayon 解构加 state_clones，并在 push 时克隆
old = """            let SyncFields {
                states,
                invisible_states,
                masks,
                action_idxs,
                kan_action_idxs,
            } = &mut *sync_fields.lock();"""
new = """            let SyncFields {
                states,
                invisible_states,
                masks,
                action_idxs,
                kan_action_idxs,
                state_clones,
            } = &mut *sync_fields.lock();"""
assert old in s, "patch7 destructure not found"
s = s.replace(old, new, 1)

old = """                states.push(kan_feature);
                masks.push(kan_mask);
                if let Some(invisible_state) = invisible_state.clone() {
                    invisible_states.push(invisible_state);
                }
            }

            action_idxs[index] = states.len();
            states.push(feature);
            masks.push(mask);
            if let Some(invisible_state) = invisible_state {
                invisible_states.push(invisible_state);
            }"""
new = """                states.push(kan_feature);
                masks.push(kan_mask);
                state_clones.push(Some(state.clone()));
                if let Some(invisible_state) = invisible_state.clone() {
                    invisible_states.push(invisible_state);
                }
            }

            action_idxs[index] = states.len();
            states.push(feature);
            masks.push(mask);
            state_clones.push(Some(state.clone()));
            if let Some(invisible_state) = invisible_state {
                invisible_states.push(invisible_state);
            }"""
assert old in s, "patch8 push not found"
s = s.replace(old, new, 1)

# 7) evaluate 中把 state_clones 转成 PyObject 并作为第4参数传入
old = """            let args = (states, masks, invisible_states);
            self.engine
                .bind_borrowed(py)
                .call_method1(intern!(py, "react_batch"), args)
                .context("failed to execute `react_batch` on Python engine")?
                .extract()
                .context("failed to extract to Rust type")"""
new = """            let py_states: Vec<PyObject> = if self.needs_state {
                let clones: Vec<_> = sync_fields.state_clones.drain(..).collect();
                clones
                    .into_iter()
                    .map(|opt| match opt {
                        Some(st) => Py::new(py, st).map(|b| b.unbind()),
                        None => Ok(py.None()),
                    })
                    .collect::<PyResult<Vec<_>>>()?
            } else {
                sync_fields.state_clones.clear();
                vec![]
            };

            let result = if self.needs_state {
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
            };
            result
                .context("failed to execute `react_batch` on Python engine")?
                .extract()
                .context("failed to extract to Rust type")"""
assert old in s, "patch9 evaluate not found"
s = s.replace(old, new, 1)

assert s != orig
io.open(P, "w", encoding="utf-8").write(s)
print("PATCHED", P, "len", len(orig), "->", len(s))
