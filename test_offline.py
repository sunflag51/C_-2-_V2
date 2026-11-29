"""人工データによる計算テスト。実際の売買成績を検証するものではない。"""
import numpy as np
import pandas as pd
from main import snapshot, relative, week_ind, daily_ind, contiguous, price_chart, rs_chart, pressure_chart
ix=pd.bdate_range('2022-01-03',periods=800)
sched=pd.DataFrame({'market_open':ix.tz_localize('UTC')+pd.Timedelta(hours=14,minutes=30),'market_close':ix.tz_localize('UTC')+pd.Timedelta(hours=21)},index=ix)
def gen(slope):
    c=100*np.exp(np.arange(len(ix))*slope); return pd.DataFrame({'Open':c*.997,'High':c*1.01,'Low':c*.98,'Close':c,'Volume':100000.},index=ix)
b=gen(.0005); d=gen(.001); cut=ix[-1]; a=snapshot(d,b,sched,cut)
assert a is not None and a['r'].RS20>0
assert np.isclose(a['r'].RS20,100*(np.exp(.0005*20)-1))
assert a['x'].OBV20==100
assert a['checks']['通常週の出来高が直前10週の通常週平均以上（設定倍率）'] is False
assert '強い確認候補' not in a['state']
assert np.isclose(a['q'].Prior12,a['w'].High.iloc[-13:-1].max())
assert a['cloud_dist']>0
# 未来データが入っていても基準日以降は使わない
cut2=ix[-3]; a2=snapshot(d,b,sched,cut2); assert a2['f'].index[-1]==cut2 and a2['w'].index[-1]<cut2
# 取引時間短縮の週は出来高判定を保留
sc=sched.copy(); sc.loc[cut,'market_close']=sc.loc[cut,'market_close']-pd.Timedelta(hours=3.5)
a3=snapshot(d,b,sc,cut); assert not a3['reg'] and a3['checks']['通常週の出来高が直前10週の通常週平均以上（設定倍率）'] is None
# 欠損を埋めない
missing=d.drop(ix[-10]); a4=snapshot(missing,b,sched,cut); assert len(a4['f'])==9 and a4['state']=='データ不足・判定保留'
# RS上昇だけでも株価が下落しているケース
fall=gen(-.0005); worse=gen(-.002); af=snapshot(fall,worse,sched,cut); assert af['r'].RS20>0 and af['x'].R20<0 and '強い確認候補' not in af['state']
# Plotlyオブジェクト構築確認
for fig in (price_chart(a['f'].tail(126)),price_chart(a['w'].tail(104),True),rs_chart(a['rs']),pressure_chart(a['f'])): assert len(fig.data)>0
print('PASS: RS式、未来参照防止、週高値、短縮週、欠損、相対強さと株価下落の区別、チャート構築')
