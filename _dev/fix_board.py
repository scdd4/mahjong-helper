"""修复 board.rs 的 encode_obs_py：pyo3 0.25 需显式转 PyArray。"""
import io

P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/board.rs"
s = io.open(P, encoding="utf-8").read()
orig = s

old = '''    #[pyo3(name = "encode_obs")]
    fn encode_obs_py(&self, player_id: u8, version: u32) -> (Array2<f32>, Array1<bool>) {
        self.player_states[player_id as usize].encode_obs(version, false)
    }'''
new = '''    #[pyo3(name = "encode_obs")]
    fn encode_obs_py<'py>(
        &self,
        player_id: u8,
        version: u32,
        py: pyo3::Python<'py>,
    ) -> (pyo3::Bound<'py, numpy::PyArray2<f32>>, pyo3::Bound<'py, numpy::PyArray1<bool>>) {
        let (obs, mask) = self.player_states[player_id as usize].encode_obs(version, false);
        let obs = numpy::PyArray2::from_owned_array(py, obs);
        let mask = numpy::PyArray1::from_owned_array(py, mask);
        (obs, mask)
    }'''
assert old in s, "encode_obs_py not found"
s = s.replace(old, new, 1)
assert s != orig
io.open(P, "w", encoding="utf-8").write(s)
print("FIXED", len(orig), "->", len(s))
