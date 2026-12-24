// 批量向听/进张求解：stdin 每行 {"hand":"1234m56p..."}，stdout 每行对应
// {"discards":[{tile,shanten,ukeireTotal}],"shanten":N}
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf-8');
const m = html.match(/<script id="mj-core">([\s\S]*?)<\/script>/);
(0, eval)(m[1]);  // 间接 eval：var MJ 落到全局作用域
const lines = fs.readFileSync(0, 'utf-8').split('\n');
const out = [];
for (const line of lines) {
  if (!line.trim()) continue;
  const req = JSON.parse(line);
  try {
    const counts = MJ.parseTiles(req.hand);
    const res = MJ.analyze(counts, {});
    const ds = (res.discards || []).map(d => ({
      tile: d.tile, shanten: d.shanten, ukeireTotal: d.ukeireTotal || 0,
    }));
    out.push(JSON.stringify({ ok: true, shanten: res.shanten, discards: ds }));
  } catch (e) {
    out.push(JSON.stringify({ ok: false, err: String(e.message || e) }));
  }
}
process.stdout.write(out.join('\n') + '\n');
