# 米国11セクター 第2ステージ探索 v2.0.0
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

VERSION = '2.0.0'
SECTORS = {'XLC':'通信サービス','XLY':'一般消費財','XLP':'生活必需品','XLE':'エネルギー','XLF':'金融','XLV':'ヘルスケア','XLI':'資本財','XLB':'素材','XLRE':'不動産','XLK':'情報技術','XLU':'公益事業'}
EXAMPLES = {'XLC':'GOOG,META,NFLX','XLY':'AMZN,TSLA,HD','XLP':'WMT,COST,PG','XLE':'XOM,CVX,SLB','XLF':'JPM,GS,BAC','XLV':'LLY,UNH,JNJ','XLI':'CAT,GE,UNP','XLB':'SHW,LIN,APD','XLRE':'PLD,AMT,EQIX','XLK':'NVDA,MSFT,AAPL','XLU':'NEE,DUK,SO'}

def valid(x):
    return pd.notna(x) and np.isfinite(x)
def fmt(x, n=2, suffix='', signed=False):
    if not valid(x): return '不明'
    return f'{x:+.{n}f}{suffix}' if signed else f'{x:.{n}f}{suffix}'
def status(x):
    return '不明' if x is None or pd.isna(x) else ('成立' if x else '未成立')
def cmp(a,b,op='>'):
    if not valid(a) or not valid(b): return None
    return bool(a>b if op=='>' else a>=b)
def last(s): return s.iloc[-1] if len(s) else np.nan

def clean(df):
    if df is None or df.empty: return pd.DataFrame()
    d=df.copy()
    if isinstance(d.columns,pd.MultiIndex):
        d.columns=d.columns.get_level_values(0)
    d=d.loc[:,~d.columns.duplicated()]
    cols=['Open','High','Low','Close','Volume']
    if not set(cols).issubset(d.columns): return pd.DataFrame()
    d=d[cols].apply(pd.to_numeric,errors='coerce')
    d.index=pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    d=d[~d.index.duplicated(keep='last')].sort_index()
    d=d.where(np.isfinite(d)).dropna(subset=cols)
    return d[(d.Close>0)&(d.Volume>=0)&(d.High>=d.Low)]

def calendar(start,end):
    import pandas_market_calendars as mcal
    s=mcal.get_calendar('NYSE').schedule(start_date=start,end_date=end)
    s.index=pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    return s

def daily_ind(d):
    d=d.copy(); c=d.Close; v=d.Volume; h=d.High; l=d.Low
    for n in (20,50,150,200): d[f'MA{n}']=c.rolling(n).mean()
    d['MA200_delta']=d.MA200.diff(20)
    for n in (5,20,60): d[f'R{n}']=c.pct_change(n,fill_method=None)*100
    d['High252']=h.rolling(252).max(); d['Drawdown252']=(c/d.High252-1)*100
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    # Wilder ATR（初期値は最初の14本の単純平均）
    seed=tr.copy()*np.nan
    if len(tr)>=14:
        seed.iloc[13]=tr.iloc[:14].mean(); seed.iloc[14:]=tr.iloc[14:]
    d['ATR']=seed.ewm(alpha=1/14,adjust=False,ignore_na=True).mean()
    mfm=((2*c-h-l)/(h-l).replace(0,np.nan)).fillna(0)
    mfv=mfm*v
    d['CMF']=mfv.rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    d['OBV']=(np.sign(c.diff()).fillna(0)*v).cumsum()
    d['AD']=mfv.cumsum()
    # 20日累積変化を同期間出来高合計で割り、-100〜100の比較用指標にする
    den=v.rolling(20).sum().replace(0,np.nan)
    d['OBV20']=d.OBV.diff(20)/den*100
    d['AD20']=d.AD.diff(20)/den*100
    for col in ('CMF','OBV20','AD20'): d[col+'_d5']=d[col].diff(5)
    return cloud(d)

def cloud(d):
    h=d.High; l=d.Low
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    # 現在の位置に表示される雲。未来の価格を参照しない。
    d['SpanA']=((mid(9)+mid(26))/2).shift(26)
    d['SpanB']=mid(52).shift(26)
    d['CloudTop']=d[['SpanA','SpanB']].max(axis=1,skipna=False)
    d['CloudBottom']=d[['SpanA','SpanB']].min(axis=1,skipna=False)
    return d

def week_ind(d,sched,cut):
    # 当週が終了し、予定された全営業日のデータが存在する場合だけ確定週にする。
    sc=sched.copy(); sc['week']=sc.index.to_period('W-FRI')
    rows=[]
    for _, g in sc.groupby('week',sort=True):
        ix=g.index
        if ix[-1]>cut: continue
        if not ix.isin(d.index).all(): continue
        a=d.loc[ix]; hours=(g.market_close-g.market_open).dt.total_seconds().sum()/3600
        rows.append(dict(Date=ix[-1],Open=a.Open.iloc[0],High=a.High.max(),Low=a.Low.min(),Close=a.Close.iloc[-1],Volume=a.Volume.sum(),Sessions=len(ix),Hours=hours))
    if not rows: return pd.DataFrame()
    w=pd.DataFrame(rows).set_index('Date')
    # 欠落週があればその前の履歴を切り、連続週で計算する
    weeks=w.index.to_period('W-FRI').asi8
    gaps=np.flatnonzero(np.diff(weeks)>1)
    if len(gaps): w=w.iloc[gaps[-1]+1:].copy()
    w['MA30']=w.Close.rolling(30).mean(); w['MA30_d4']=w.MA30.diff(4)
    w['Prior12']=w.High.shift(1).rolling(12).max()
    w['Prior12_at_prev']=w.Prior12.shift(1)
    # 通常週の出来高は直前10確定週のうち通常週だけの平均を基準にする（最低5週）。
    normal=w.Volume.where((w.Sessions==5)&(w.Hours>=32.49))
    w['VolRatio']=w.Volume/normal.shift(1).rolling(10,min_periods=5).mean().replace(0,np.nan)
    hourly=w.Volume/w.Hours.replace(0,np.nan)
    w['HourRatio']=hourly/hourly.shift(1).rolling(10).mean().replace(0,np.nan)
    return cloud(w)

def relative(d,b):
    # 欠損を埋めず、日付が一致する終値だけを使用する
    p=pd.concat([d.Close.rename('asset'),b.Close.rename('base')],axis=1,join='inner').dropna()
    r=p.asset/p.base
    z=pd.DataFrame({'ratio':r})
    for n in (5,20,60): z[f'RS{n}']=r.pct_change(n,fill_method=None)*100
    z['RS20_d5']=z.RS20.diff(5)
    z['RSMA20']=r.rolling(20).mean(); z['RSMA50']=r.rolling(50).mean()
    return z

def contiguous(d, expected, cut):
    # 直近まで連続した予定取引日だけを残す。欠損で期間が伸びるのを防ぐ。
    ix=expected[expected<=cut]; d=d.loc[d.index.intersection(ix)]
    missing=ix[~ix.isin(d.index)]
    if len(missing): d=d.loc[d.index>missing[-1]]
    return d

def snapshot(d,b,sched,cut,volume_min=1.2):
    d=contiguous(d,sched.index,cut); b=contiguous(b,sched.index,cut)
    if d.empty or b.empty or d.index[-1]!=cut or b.index[-1]!=cut: return None
    f=daily_ind(d); w=week_ind(d,sched,cut); rs=relative(d,b)
    x=f.iloc[-1]; q=w.iloc[-1] if not w.empty else pd.Series(dtype=float); r=rs.iloc[-1]
    get=lambda s,k:s.get(k,np.nan)
    prior=get(q,'Prior12'); close=get(q,'Close'); slope=get(q,'MA30_d4'); ma=get(q,'MA30')
    reg=bool(get(q,'Sessions')==5 and get(q,'Hours')>=32.49)
    checks={
      '市場に対する20日RSがプラス':cmp(r.RS20,0),
      '5日RSがプラス':cmp(r.RS5,0),
      '20日RSが5日前より改善':cmp(r.RS20_d5,0),
      'RSラインが20日RS移動平均より上':cmp(r.ratio,r.RSMA20),
      '株価自身の20日騰落がプラス':cmp(x.R20,0),
      '日足終値が50日線より上':cmp(x.Close,x.MA50),
      '週終値が30週線より上':cmp(close,ma),
      '30週線が4週前より上向き':cmp(slope,0),
      '日足終値が日足の雲より上':cmp(x.Close,x.CloudTop),
      '週終値が週足の雲より上':cmp(close,get(q,'CloudTop')),
      'CMF20がプラス':cmp(x.CMF,0),
      'CMF20が5日前より改善':cmp(x.CMF_d5,0),
      'OBV20がプラス':cmp(x.OBV20,0),
      'OBV20が5日前より改善':cmp(x.OBV20_d5,0),
      'A/D20がプラス':cmp(x.AD20,0),
      'A/D20が5日前より改善':cmp(x.AD20_d5,0),
      '週終値が直前12確定週の高値を突破':cmp(close,prior),
      '通常週の出来高が直前10週の通常週平均以上（設定倍率）':cmp(get(q,'VolRatio'),volume_min,'>=') if reg else None,
    }
    vals=list(checks.values()); groups={'相対的な強さ':vals[:4],'株価自身の回復':vals[4:6],'長期トレンド・雲':vals[6:10],'売買圧力':vals[10:16],'高値・出来高':vals[16:]}
    def all_true(a): return all(v is True for v in a)
    # 過去に高値突破したかは別の観測。現在の定着と直近の突破を混同しない。
    core=vals[6:10]; strength=vals[:4]; pressure=vals[10:16]
    pressure_ok=sum(v is True for v in [pressure[0],pressure[2],pressure[4]])>=2 and sum(v is True for v in [pressure[1],pressure[3],pressure[5]])>=2
    if any(v is None for v in vals[:17]): state='データ不足・判定保留'
    elif all_true(core) and all_true(strength) and all_true(vals[4:6]) and pressure_ok and vals[16] is True and vals[17] is True: state='第2ステージ移行・継続の強い確認候補'
    elif all_true(core) and vals[0] is True and vals[5] is True: state='第2ステージの形・追加確認待ち'
    elif all_true(strength): state='相対強さの改善・監視候補'
    elif vals[0] is True: state='市場より底堅い・改善未確認'
    elif vals[0] is False and vals[1] is False: state='相対的に弱い・監視継続'
    else: state='条件不足・方向確認待ち'
    cloud_dist=(x.Close-x.CloudTop)/x.ATR if valid(x.ATR) and x.ATR>0 and valid(x.CloudTop) else np.nan
    return dict(f=f,w=w,rs=rs,x=x,q=q,r=r,checks=checks,groups=groups,state=state,reg=reg,cloud_dist=cloud_dist,pressure_ok=pressure_ok)

def summary_row(t,a):
    x,q,r=a['x'],a['q'],a['r']; v=lambda k:q.get(k,np.nan)
    return {'銘柄':t,'業種':SECTORS.get(t,''),'判定':a['state'],'20日騰落%':x.R20,'RS5日%':r.RS5,'RS20日%':r.RS20,'RS60日%':r.RS60,'RS20の5日改善pt':r.RS20_d5,'CMF20':x.CMF,'CMF5日差':x.CMF_d5,'OBV20':x.OBV20,'OBV5日差':x.OBV20_d5,'A/D20':x.AD20,'A/D5日差':x.AD20_d5,'週終値':v('Close'),'30週線':v('MA30'),'30週線4週差':v('MA30_d4'),'12週高値':v('Prior12'),'週出来高比':v('VolRatio'),'時間補正出来高比':v('HourRatio'),'週雲上限':v('CloudTop'),'日足雲距離ATR':a['cloud_dist'],'確定週':str(a['w'].index[-1].date()) if len(a['w']) else '不明'}

def stylefig(fig,height=460):
    fig.update_layout(template='plotly_white',height=height,margin=dict(l=40,r=20,t=35,b=60),font=dict(color='#111111',size=12),legend=dict(orientation='h',y=1.04,x=0),hovermode='x unified',paper_bgcolor='white',plot_bgcolor='white')
    fig.update_xaxes(showgrid=True,gridcolor='#e9e9e9'); fig.update_yaxes(showgrid=True,gridcolor='#e9e9e9',side='right')
    return fig

def price_chart(d,weekly=False):
    f=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.77,.23],vertical_spacing=.06)
    f.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name='株価',increasing_line_color='#d62728',decreasing_line_color='#16864b'),row=1,col=1)
    for col,color in ([('MA30','#225cc4')] if weekly else [('MA20','#e98d18'),('MA50','#225cc4'),('MA200','#7742a0')]):
        if col in d: f.add_trace(go.Scatter(x=d.index,y=d[col],name=col,mode='lines',line=dict(color=color,width=1.6)),row=1,col=1)
    f.add_trace(go.Scatter(x=d.index,y=d.CloudTop,name='雲上限',line=dict(color='#9aa7b1',width=1),mode='lines'),row=1,col=1)
    f.add_trace(go.Scatter(x=d.index,y=d.CloudBottom,name='雲下限',line=dict(color='#9aa7b1',width=1),fill='tonexty',fillcolor='rgba(130,160,190,0.18)',mode='lines'),row=1,col=1)
    if weekly and 'Prior12' in d: f.add_trace(go.Scatter(x=d.index,y=d.Prior12,name='直前12週高値',line=dict(dash='dot',color='#a05c18')),row=1,col=1)
    f.add_trace(go.Bar(x=d.index,y=d.Volume,name='出来高',marker_color=np.where(d.Close>=d.Open,'#d62728','#16864b')),row=2,col=1)
    f.update_layout(xaxis_rangeslider_visible=False); f.update_xaxes(rangebreaks=[dict(bounds=['sat','mon'])] if not weekly else [])
    return stylefig(f,550)

def rs_chart(rs,n=126):
    a=rs.tail(n); base=a.ratio.iloc[0]; f=go.Figure()
    for k,label,color in [('ratio','RS（基準100）','#2364bc'),('RSMA20','RS 20日線','#e98d18'),('RSMA50','RS 50日線','#7742a0')]: f.add_scatter(x=a.index,y=a[k]/base*100,name=label,line=dict(color=color))
    f.add_hline(y=100,line_dash='dot',line_color='gray'); return stylefig(f,360)

def pressure_chart(f,n=126):
    a=f.tail(n); g=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.09,subplot_titles=['CMF20','OBV20（出来高で正規化）','A/D20（出来高で正規化）'])
    for i,k in enumerate(['CMF','OBV20','AD20'],1):
        g.add_trace(go.Scatter(x=a.index,y=a[k],name=k,line=dict(color='#2264ad')),row=i,col=1); g.add_hline(y=0,line_dash='dot',line_color='gray',row=i,col=1)
    return stylefig(g,600)

def report(t,a,base='SPY'):
    x,q,r=a['x'],a['q'],a['r']; f=lambda k:fmt(q.get(k,np.nan)); ds=str(a['f'].index[-1].date()); wd=str(a['w'].index[-1].date()) if len(a['w']) else '不明'
    lines=[f'{t} {SECTORS.get(t,"")}｜{a["state"]}｜確定日足 {ds}／確定週 {wd}',f'20日騰落 {fmt(x.R20,suffix="%",signed=True)}｜RS対{base} 5日 {fmt(r.RS5,signed=True)}%／20日 {fmt(r.RS20,signed=True)}%／60日 {fmt(r.RS60,signed=True)}%｜20日RSの5日改善 {fmt(r.RS20_d5,signed=True)}pt',f'CMF20 {fmt(x.CMF,3)}（5日差 {fmt(x.CMF_d5,3,signed=True)}）｜OBV20 {fmt(x.OBV20)}（5日差 {fmt(x.OBV20_d5,signed=True)}）｜A/D20 {fmt(x.AD20)}（5日差 {fmt(x.AD20_d5,signed=True)}）',f'日終値 {fmt(x.Close)}｜20日線 {fmt(x.MA20)}｜50日線 {fmt(x.MA50)}｜200日線 {fmt(x.MA200)}｜日雲上限 {fmt(x.CloudTop)}｜終値−雲上限/ATR {fmt(a["cloud_dist"],signed=True)}',f'週終値 {f("Close")}｜30週線 {f("MA30")}｜30週線4週差 {f("MA30_d4")}｜直前12週高値 {f("Prior12")}｜週雲上限 {f("CloudTop")}｜週出来高比 {f("VolRatio")}｜時間補正比 {f("HourRatio")}｜週営業日 {f("Sessions")}｜通常週 {a["reg"]}']
    for k,v in a['groups'].items(): lines.append(f'{k}：成立 {sum(x is True for x in v)}/{len(v)}、不明 {sum(x is None for x in v)}')
    return '\n'.join(lines)

# Streamlit UI。純粋計算部は外部通信なしでテストできる。
def app():
    import streamlit as st
    import yfinance as yf
    st.set_page_config(page_title='米国11セクター｜第2ステージ探索',layout='wide')
    st.title('米国11セクター｜第2ステージ探索')
    st.caption(f'v{VERSION} ｜ 価格・相対強さ・売買圧力を別々に確認。売買の自動指示ではありません。')
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert('America/New_York').date()
    @st.cache_data(ttl=900,show_spinner=False)
    def fetch(t,start,end):
        # 調整済OHLCを明示。配当・分割を考慮する系列で、実際の約定価格とは異なる。
        return clean(yf.download(t,start=str(start),end=str(end),auto_adjust=True,progress=False,threads=False,timeout=20))
    with st.sidebar:
        st.header('分析設定')
        chosen=st.date_input('基準日（米国の日付）',value=today,max_value=today,min_value=datetime(2005,1,1).date())
        length=st.selectbox('グラフの表示期間（日足）',[63,126,252,504],index=1)
        vol=st.slider('通常週の出来高確認倍率',1.0,2.0,1.2,.1)
        if st.button('データ再取得'): st.cache_data.clear(); st.rerun()
        st.caption('分析には基準日前約3年の履歴を使用。未終了日・未確定週は判定から除外。')
    start=chosen-timedelta(days=1100); end=chosen+timedelta(days=1)
    try: sched=calendar(start,chosen+timedelta(days=7))
    except Exception as e: st.error(f'取引日カレンダー取得失敗：{e}'); return
    eligible=sched[(sched.index<=pd.Timestamp(chosen)) & (sched.market_close+pd.Timedelta(minutes=30)<=now)]
    if eligible.empty: st.error('確定取引日がありません。'); return
    target=eligible.index[-1]
    with st.spinner('市場と11セクターの株価を取得しています…'):
        data={}; errors={}
        for t in ['SPY',*SECTORS]:
            try:
                d=fetch(t,start,end); data[t]=d.loc[d.index<=target] if not d.empty else d
                if d.empty: errors[t]='データなし'
            except Exception as e: errors[t]=str(e); data[t]=pd.DataFrame()
    b=data.get('SPY',pd.DataFrame())
    if b.empty: st.error('SPYが取得できないため判定できません。'); return
    cut=b.index[-1]
    if cut!=target: st.warning(f'予定確定日 {target.date()} のSPYが未取得。直近取得済み日 {cut.date()} の分析です。')
    b=contiguous(b,sched.index,cut)
    if b.empty: st.error('SPYの連続した日足がありません。'); return
    results={}
    for t in SECTORS:
        d=data[t]
        if d.empty or cut not in d.index: errors[t]='共通基準日のデータなし'; continue
        a=snapshot(d.loc[:cut],b,sched,cut,vol)
        if a is not None: results[t]=a
        else: errors[t]='比較可能な日足なし'
    st.caption(f'予定確定日 {target.date()} ｜ 共通基準日 {cut.date()} ｜ 比較可能 {len(results)}/11 ｜ Yahoo Finance 調整済価格')
    if errors: st.warning('取得・比較できない銘柄：'+' ／ '.join(f'{k}: {v}' for k,v in errors.items()))
    m=daily_ind(b); mw=week_ind(b,sched,cut); x=m.iloc[-1]; q=mw.iloc[-1] if len(mw) else pd.Series(dtype=float)
    tab1,tab2,tab3,tab4=st.tabs(['① 市場全体','② 11セクター探索','③ セクター詳細','④ 個別株・相談'])
    with tab1:
        st.subheader('米国市場の地合い（SPY）')
        c=st.columns(3); c[0].metric('20日騰落',fmt(x.R20,suffix='%',signed=True)); c[1].metric('252日高値から',fmt(x.Drawdown252,suffix='%',signed=True)); c[2].metric('30週線の4週変化',fmt(q.get('MA30_d4',np.nan),signed=True))
        c=st.columns(3); c[0].metric('日終値',fmt(x.Close)); c[1].metric('確定週終値',fmt(q.get('Close',np.nan))); c[2].metric('30週線',fmt(q.get('MA30',np.nan)))
        above=cmp(q.get('Close',np.nan),q.get('MA30',np.nan)); rising=cmp(q.get('MA30_d4',np.nan),0)
        st.info('長期の形：週終値が30週線より上 '+status(above)+'／30週線上向き '+status(rising)+'。短期20日騰落と別々に見ます。')
        st.plotly_chart(price_chart(m.tail(length)),use_container_width=True)
        if len(mw): st.plotly_chart(price_chart(mw.tail(104),True),use_container_width=True)
    if not results: st.error('比較可能なセクターがありません。'); return
    table=pd.DataFrame([summary_row(t,a) for t,a in results.items()]).sort_values('RS20日%',ascending=False,na_position='last')
    with tab2:
        st.subheader('11セクターを同じ日付で比較')
        st.caption('RSはETF終値/SPY終値の比率の変化。順位は取得できたセクターのみ。')
        st.dataframe(table.round(3),hide_index=True,use_container_width=True)
        st.download_button('11セクター比較 CSV',table.to_csv(index=False).encode('utf-8-sig'),'sector_comparison.csv','text/csv')
        g=go.Figure(go.Bar(x=table['RS20日%'],y=table['銘柄'],orientation='h',marker_color=np.where(table['RS20日%']>=0,'#d62728','#16864b'),text=table['RS20日%'].round(2),textposition='auto'))
        g.update_yaxes(autorange='reversed'); g.update_xaxes(title='SPYに対する20日RS（%）'); st.plotly_chart(stylefig(g,420),use_container_width=True)
        g=go.Figure()
        for t,a in results.items():
            z=a['rs'].ratio.reindex(b.index[-length:]); first=z.first_valid_index()
            if first is not None and first==z.index[0]: g.add_scatter(x=z.index,y=z/z.loc[first]*100,name=t+' '+SECTORS[t],connectgaps=False)
        g.add_hline(y=100,line_dash='dot'); st.plotly_chart(stylefig(g,430),use_container_width=True)
        st.caption('全銘柄の基準日が揃う系列のみ、表示開始日を100として比較。')
        rank=pd.DataFrame({t:a['rs'].RS20 for t,a in results.items()}).reindex(b.index[-60:]); counts=rank.notna().sum(axis=1); rank=rank.rank(axis=1,ascending=False,method='min')
        # 全対象が揃った日のみ順位を表示（取得不足を隠さない）
        rank.loc[counts!=11,:]=np.nan
        if rank.notna().any().any():
            g=go.Figure(go.Heatmap(z=rank.T.values,x=rank.index,y=rank.columns,zmin=1,zmax=11,colorscale=[[0,'#ba3b36'],[.5,'#f8f7ef'],[1,'#287c5a']],colorbar=dict(title='順位')))
            st.plotly_chart(stylefig(g,400),use_container_width=True)
        else: st.info('全11セクターが揃った順位履歴がないため、ヒートマップを保留します。')
        st.caption('赤に近いほど上位。欠損日は順位なし。')
        leader=rank.apply(lambda row: row.idxmin() if row.notna().all() and len(row)==11 else None,axis=1)
        if leader.notna().any():
            st.subheader('首位セクターの移り変わり（過去60営業日）')
            palette=['#7357a5','#da8831','#8b6c43','#b65142','#2473ad','#328e79','#666fa8','#a67b25','#b15986','#405bb0','#6e8b36']
            lg=go.Figure()
            for i,t in enumerate(SECTORS):
                lg.add_bar(x=leader.index,y=np.where(leader.eq(t),1,0),name=t,marker_color=palette[i],hovertemplate='%{x|%Y-%m-%d} '+t+'<extra></extra>')
            lg.update_layout(barmode='stack',bargap=.04); lg.update_yaxes(visible=False); lg.update_xaxes(rangebreaks=[dict(bounds=['sat','mon'])]); st.plotly_chart(stylefig(lg,220),use_container_width=True)
            st.caption('20日RS首位を色で表示。首位同率は表の並び順で代表1銘柄。11セクターが揃わない日は空白。')
    with tab3:
        selected=st.selectbox('詳しく見るセクター',list(table['銘柄']),format_func=lambda t:f'{t}｜{SECTORS[t]}',index=0)
        a=results[selected]; st.subheader(a['state'])
        st.caption('各グループは独立判定。点数の合計で購入可否は決めません。')
        rows=[]
        for k,v in a['groups'].items(): rows.append({'観点':k,'成立':f'{sum(x is True for x in v)}/{len(v)}','不明':sum(x is None for x in v)})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        st.dataframe(pd.DataFrame([{'確認条件':k,'判定':status(v)} for k,v in a['checks'].items()]),hide_index=True,use_container_width=True)
        if a['pressure_ok']: st.info('売買圧力：3指標中2つ以上がプラス、かつ2つ以上が5日前より改善。実際の資金流入額ではありません。')
        else: st.warning('売買圧力の改善確認が不足。RSだけで上昇成立と判断しません。')
        if not a['reg']: st.warning('直近確定週は短縮週・祝日週、または不明。通常週の出来高による確認は保留。時間補正比は参考のみ。')
        st.subheader('日足・週足の頭上抵抗')
        st.plotly_chart(price_chart(a['f'].tail(length)),use_container_width=True)
        if len(a['w']): st.plotly_chart(price_chart(a['w'].tail(104),True),use_container_width=True)
        qq=a['q']; xx=a['x']; levels={'直前12確定週高値':qq.get('Prior12',np.nan),'週足雲上限':qq.get('CloudTop',np.nan),'30週線':qq.get('MA30',np.nan),'日足雲上限':xx.CloudTop}
        st.dataframe(pd.DataFrame([{'価格の目印':k,'ドル':v,'日終値からの距離%':(v/xx.Close-1)*100 if valid(v) else np.nan,'位置':'上（抵抗候補）' if valid(v) and v>xx.Close else ('下または同値' if valid(v) else '不明')} for k,v in levels.items()]).round(2),hide_index=True,use_container_width=True)
        st.caption('通常週出来高比の分母は直前10確定週のうち通常週の平均（最低5週）。時間補正比は直前10週の1時間当たり出来高平均。週足指標は最新確定週の値。距離は最新確定日足の終値に対するもの。雲距離ATR＝（日終値−日足雲上限）/ATR。プラスは上。')
        st.subheader('SPYとの相対的な強さ（RS）'); st.plotly_chart(rs_chart(a['rs'],length),use_container_width=True)
        st.subheader('出来高から推測した売買圧力'); st.plotly_chart(pressure_chart(a['f'],length),use_container_width=True)
        st.caption('CMF：終値位置と出来高、OBV：前日比の方向と出来高、A/D：終値位置と出来高の累積。OBV/A/Dの20日変化は20日出来高合計で正規化×100。CMFとA/Dは同系統で独立した証拠ではありません。')
    with tab4:
        st.subheader(f'{selected} 内の個別株を比較')
        st.caption('例示銘柄は固定リスト。現在のETF構成銘柄を自動取得する機能ではありません。所属は利用者が確認してください。')
        raw=st.text_input('米国銘柄コード（カンマ区切り・最大10）',value=EXAMPLES[selected],key='symbols_'+selected)
        import re
        tokens=list(dict.fromkeys(re.split(r'[,\s、]+',raw.upper().strip())))
        symbols=[t for t in tokens if re.fullmatch(r'[A-Z][A-Z0-9.\-]{0,11}',t)][:10]
        if st.button('個別株を探索',type='primary'):
            st.session_state['stock_run']=(selected,str(cut.date()),float(vol),tuple(symbols))
        stock={}; stock_report=[]
        if st.session_state.get('stock_run')==(selected,str(cut.date()),float(vol),tuple(symbols)):
            with st.spinner('個別株を分析中…'):
                for t in symbols:
                    try:
                        dd=fetch(t,start,end); aa=snapshot(dd.loc[:cut],b,sched,cut,vol) if not dd.empty else None
                        if aa is None: st.warning(t+'：共通日のデータ不足'); continue
                        rr=relative(aa['f'],a['f']); against=last(rr.RS20) if len(rr) and rr.index[-1]==cut else np.nan
                        stock[t]=(aa,against,rr)
                    except Exception as e: st.warning(f'{t}：取得失敗 {e}')
            if stock:
                st.dataframe(pd.DataFrame([dict(summary_row(t,v[0]),**{'対セクターRS20日%':v[1]}) for t,v in stock.items()]).sort_values('対セクターRS20日%',ascending=False).round(3),hide_index=True,use_container_width=True)
                t=st.selectbox('個別株詳細',list(stock)); aa,against,rr=stock[t]
                st.info(f'{t}：{aa["state"]}｜SPY比RS20日 {fmt(aa["r"].RS20,suffix="%",signed=True)}｜{selected}比RS20日 {fmt(against,suffix="%",signed=True)}。判定本体は対SPY、対セクターは補助。')
                st.plotly_chart(price_chart(aa['f'].tail(length)),use_container_width=True)
                if len(aa['w']): st.plotly_chart(price_chart(aa['w'].tail(104),True),use_container_width=True)
                if len(rr): st.plotly_chart(rs_chart(rr,length),use_container_width=True)
                st.plotly_chart(pressure_chart(aa['f'],length),use_container_width=True)
                st.dataframe(pd.DataFrame([{'確認条件':k,'判定':status(v)} for k,v in aa['checks'].items()]),hide_index=True,use_container_width=True)
                stock_report=[report(t,v[0])+f'\n対{selected}20日RS {fmt(v[1],signed=True)}%' for t,v in stock.items()]
        st.subheader('ChatGPTへの相談文')
        body='【米国市場・セクター第2ステージ探索 v'+VERSION+'】\n共通基準日 '+str(cut.date())+f'／比較 {len(results)}/11\nSPY日終値 {fmt(x.Close)}｜20日騰落 {fmt(x.R20,suffix="%",signed=True)}｜252日高値から {fmt(x.Drawdown252,suffix="%",signed=True)}｜週終値 {fmt(q.get("Close",np.nan))}｜30週線 {fmt(q.get("MA30",np.nan))}｜30週線4週差 {fmt(q.get("MA30_d4",np.nan),signed=True)}\n【11セクター】\n'+'\n\n'.join(report(t,results[t]) for t in table['銘柄'])+'\n【選択セクターの条件】\n'+selected+'\n'+'\n'.join(k+'：'+status(v) for k,v in a['checks'].items())+'\n【個別株】\n'+ ('\n\n'.join(stock_report) if stock_report else '未分析')+'\n【お願い】このデータだけで、初心者向けに結論、市場、RS、CMF・OBV・A/D、頭上抵抗、第2ステージ、未成立条件を説明してください。事実と解釈、不明を分け、売買を断定しないでください。'
        st.code(body,language=None); st.caption('コード欄右上のコピー操作、または下のテキスト保存をご利用ください。')
        st.download_button('相談文をテキスト保存',body,'chatgpt_report.txt','text/plain')
    st.divider(); st.caption('探索用の独自ルールであり、第2ステージの正式な統一定義や検証済み売買戦略ではありません。価格は配当・分割調整済み。将来上昇を保証しません。データ欠損・遅延・銘柄所属・短縮週に注意してください。')

if __name__=='__main__':
    app()
