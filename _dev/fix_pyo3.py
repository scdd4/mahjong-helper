"""修复 pyo3 0.25 兼容性：直接传 Vec<Option<PlayerState>> 让 pyo3 自动转 PyObject。"""
import io
P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/agent/mortal.rs"
s = io.open(P, encoding="utf-8").read()
old = """            let py_states: Vec<PyObject> = if self.needs_state {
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
            };"""
new = """            let py_states: Vec<Option<PlayerState>> = if self.needs_state {
                sync_fields.state_clones.drain(..).collect()
            } else {
                sync_fields.state_clones.clear();
                vec![]
            };"""
assert old in s, "old block not found"
s = s.replace(old, new, 1)
io.open(P, "w", encoding="utf-8").write(s)
print("FIXED")
