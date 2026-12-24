"""修复 can_act_players 返回 bytes 问题：Vec<u8> -> Vec<i32>。"""
import io

P = "/home/sine/mortal-stage/Mortal-main/libriichi/src/arena/board.rs"
s = io.open(P, encoding="utf-8").read()
orig = s

old = '''    #[pyo3(name = "can_act_players")]
    fn can_act_players_py(&self) -> Vec<u8> {
        (0..4u8)
            .filter(|&i| self.player_states[i as usize].last_cans().can_act())
            .collect()
    }'''
new = '''    #[pyo3(name = "can_act_players")]
    fn can_act_players_py(&self) -> Vec<i32> {
        (0..4u8)
            .filter(|&i| self.player_states[i as usize].last_cans().can_act())
            .map(|i| i as i32)
            .collect()
    }'''
assert old in s, "can_act_players_py not found"
s = s.replace(old, new, 1)
assert s != orig
io.open(P, "w", encoding="utf-8").write(s)
print("FIXED", len(orig), "->", len(s))
