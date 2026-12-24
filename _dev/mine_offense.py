"""路径A：从 data_x64k.npz 挖掘 Mortal 的向听/进张失误率。
量化进攻覆盖层的收益上限——无需重新解析日志。
"""
import numpy as np

d = np.load('/home/sine/mjtrain/encoder/data_x64k.npz')
Xc = d['X_cand']
Xm = d['X_candmeta']
y = d['y'].astype(int)
N = len(y)
mask = Xc.sum(axis=2) > 0
sh = Xm[:, :, 1] * 6.0          # cand_meta[slot,1] = min(sh,6)/6
uk = Xm[:, :, 0] * 70.0         # cand_meta[slot,0] = uk/70

rows = np.arange(N)
chosen_sh = sh[rows, y]
chosen_uk = uk[rows, y]
min_sh = np.where(mask, sh, 99.0).min(axis=1)
# 在最小向听的候选中取最大进张（算术最优）
at_min = mask & (sh <= min_sh[:, None] + 0.01)
best_uk = np.where(at_min, uk, -1.0).max(axis=1)

regress = chosen_sh > min_sh + 0.01
uk_loss = best_uk - chosen_uk

print('samples', N)
print('regress_rate %.4f' % regress.mean())
print('mean_chosen_sh %.3f  mean_min_sh %.3f' % (chosen_sh.mean(), min_sh.mean()))
print('mean_uk_loss %.3f  median %.3f' % (uk_loss.mean(), np.median(uk_loss)))
print('uk_loss>0 rate %.4f' % (uk_loss > 0.01).mean())
print('--- by min shanten ---')
for s in range(0, 6):
    sel = np.isclose(min_sh, s)
    if sel.sum() > 50:
        print('minsh %d n %d regress %.4f uk_loss %.3f' %
              (s, sel.sum(), regress[sel].mean(), uk_loss[sel].mean()))
print('OFFENSE_DONE')
