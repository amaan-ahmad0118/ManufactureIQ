import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from pathlib import Path
import io

st.set_page_config(page_title='ManufactureIQ | Efficiency Intelligence', page_icon='🏭', layout='wide')
NUM = ['Temperature_C','Vibration_Hz','Power_Consumption_kW','Network_Latency_ms','Packet_Loss_%','Quality_Control_Defect_Rate_%','Production_Speed_units_per_hr','Predictive_Maintenance_Score','Error_Rate_%']
TARGET='Efficiency_Status'; MODES=['Active','Idle','Maintenance']; CLASSES=['Low','Medium','High']
DER=['output_per_kWh','error_per_output','network_proxy','Temperature_C_prior_deviation','Vibration_Hz_prior_deviation']
FEATURES=NUM+DER+['Operation_Mode_'+m for m in MODES]
COLORS={'Low':'#fb7185','Medium':'#fbbf24','High':'#34d399'}
LABELS=['Temperature (°C)','Vibration (Hz)','Power (kW)','Latency (ms)','Packet loss (%)','Defect rate (%)','Production speed (units/h)','Maintenance score','Error rate (%)']
BOUNDS=[(30.,90.,.1),(.1,5.,.01),(1.5,10.,.01),(1.,50.,.1),(0.,5.,.01),(0.,10.,.01),(50.,500.,1.),(0.,1.,.01),(0.,15.,.01)]
NAMES=dict(zip(NUM,LABELS)) | dict(zip(DER,['Energy productivity','Error/output ratio','Network reliability proxy','Temperature deviation','Vibration deviation']))
st.markdown('''<style>
.block-container {padding-top:2rem;max-width:1500px} [data-testid="stSidebar"] {background:#101b30} [data-testid="stMetric"] {background:#14233b;border:1px solid #283d59;padding:18px;border-radius:15px} h1,h2,h3 {letter-spacing:-.035em} .hero {background:linear-gradient(110deg,#142b4b,#163c4c);border:1px solid #30516a;border-radius:20px;padding:26px 30px;margin-bottom:20px} .eyebrow {color:#67e8f9;font-size:12px;letter-spacing:2px;font-weight:700} .hero h1 {margin:8px 0;color:white;font-size:36px} .hero p {color:#cbd5e1;margin:0} </style>''',unsafe_allow_html=True)

def engineer(d, prior=None):
    x=d[NUM].copy()
    x[DER[0]]=x[NUM[6]]/x[NUM[2]]
    x[DER[1]]=x[NUM[8]]/x[NUM[6]]
    x[DER[2]]=(1-x[NUM[4]]/100)/(1+x[NUM[3]]/100)
    for c,k in zip(NUM[:2],DER[3:]):
        if prior is None:
            mean=d.groupby('Machine_ID')[c].transform(lambda s:s.shift().rolling(5,min_periods=1).mean())
            x[k]=(d[c]-mean).abs().fillna(0)
        else:
            x[k]=(d[c]-prior[c]).abs() if len(prior) else 0.
    for m in MODES: x['Operation_Mode_'+m]=(d.Operation_Mode==m).astype(int)
    return x[FEATURES]

@st.cache_data(show_spinner='Validating dataset and training Random Forest…')
def train(raw):
    d=pd.read_csv(io.BytesIO(raw)); d.columns=d.columns.str.strip()
    required=['Date','Timestamp','Machine_ID','Operation_Mode',TARGET]+NUM
    missing=set(required)-set(d.columns)
    if missing: raise ValueError('Missing columns: '+', '.join(sorted(missing)))
    if d[required].isna().any().any(): raise ValueError('Missing values found. Supply a complete dataset as in the paper.')
    d=d.drop_duplicates().copy()
    for c in ['Machine_ID','Operation_Mode',TARGET]: d[c]=d[c].astype(str).str.strip()
    if not set(d[TARGET]).issubset(CLASSES) or not set(d.Operation_Mode).issubset(MODES): raise ValueError('Unexpected class or operation mode.')
    for c in NUM: d[c]=pd.to_numeric(d[c],errors='raise')
    if not np.isfinite(d[NUM]).all().all() or (d[[NUM[2],NUM[6]]]<=0).any().any(): raise ValueError('Invalid numeric values or nonpositive power/speed.')
    d['Datetime']=pd.to_datetime(d.Date.astype(str)+' '+d.Timestamp.astype(str),dayfirst=True,format='mixed',errors='raise')
    d=d.sort_values('Datetime',kind='stable').reset_index(drop=True)
    if len(d)<30: raise ValueError('At least 30 records required.')
    x=engineer(d); a=int(.7*len(d)); b=int(.85*len(d)); y=d[TARGET]
    if set(y.iloc[:a])!=set(CLASSES): raise ValueError('Training partition must contain all three classes.')
    scaler=StandardScaler().fit(x.iloc[:a][NUM+DER]); z=x.copy(); z[NUM+DER]=scaler.transform(x[NUM+DER])
    model=RandomForestClassifier(n_estimators=30,max_depth=10,random_state=42,n_jobs=-1).fit(z.iloc[:a],y.iloc[:a])
    prob=model.predict_proba(z); d['Prediction']=model.classes_[prob.argmax(axis=1)]; d['Confidence']=prob.max(axis=1)
    d['Partition']=np.select([d.index<a,d.index<b],['Train','Validation'],default='Test')
    test=d.iloc[b:]; val=d.iloc[a:b]; sample=test.sample(min(4000,len(test)),random_state=42)
    imp=permutation_importance(model,z.loc[sample.index],y.loc[sample.index],scoring='f1_macro',n_repeats=2,random_state=42,n_jobs=1)
    importance=pd.DataFrame({'Feature':FEATURES,'Importance':imp.importances_mean})
    metrics={'accuracy':accuracy_score(test[TARGET],test.Prediction),'f1':f1_score(test[TARGET],test.Prediction,labels=CLASSES,average='macro',zero_division=0),'val':f1_score(val[TARGET],val.Prediction,labels=CLASSES,average='macro',zero_division=0)}
    return d,model,scaler,importance,metrics

def predict(row, prior, model, scaler):
    x=engineer(pd.DataFrame([row]),prior); x[NUM+DER]=scaler.transform(x[NUM+DER]); return model.predict_proba(x)[0]

def chart(fig):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=12,r=12,t=45,b=15),legend_title_text='')
    st.plotly_chart(fig,use_container_width=True)

def composition(d, group):
    t=pd.crosstab(d[group],d[TARGET],normalize='index').reindex(columns=CLASSES,fill_value=0).mul(100).reset_index().melt(id_vars=group,var_name='Efficiency',value_name='Share (%)')
    return px.bar(t,x=group,y='Share (%)',color='Efficiency',color_discrete_map=COLORS,category_orders={'Efficiency':CLASSES},barmode='stack')

st.markdown('<div class="hero"><div class="eyebrow">MANUFACTUREIQ / INDUSTRIAL ANALYTICS</div><h1>Manufacturing Efficiency Intelligence</h1><p>Sensor data · Production performance · Network quality · Explainable AI</p></div>',unsafe_allow_html=True)
with st.sidebar:
    st.title('ManufactureIQ')
    st.caption('Research prototype • advisory mode')
    upload=st.file_uploader('Manufacturing dataset',type='csv')
    page=st.radio('Navigation',['Efficiency Prediction','Machine-Level Insights','Explainable AI','Operational Monitoring'])
    st.divider()
path=Path('Thales_Group_Manufacturing.csv')
if upload is None and not path.exists():
    st.info('Upload Thales_Group_Manufacturing.csv in the sidebar to train the model and unlock all four modules.')
    st.stop()
try: d,model,scaler,importance,metrics=train(upload.getvalue() if upload else path.read_bytes())
except Exception as e: st.error(f'Dataset processing failed: {e}'); st.stop()
with st.sidebar:
    st.subheader('Operational filters')
    machines=st.multiselect('Machine selectors',sorted(d.Machine_ID.unique()),default=sorted(d.Machine_ID.unique()))
    mode=st.selectbox('Operation mode',['All']+MODES)
    start,end=d.Datetime.min().date(),d.Datetime.max().date()
    dates=st.date_input('Time window',(start,end),min_value=start,max_value=end)
    quality=st.selectbox('Network quality',['All','Good','Moderate','Poor'])
    latency=st.slider('Maximum latency (ms)',0.,max(50.,float(d[NUM[3]].max())),max(50.,float(d[NUM[3]].max())))
    loss=st.slider('Maximum packet loss (%)',0.,max(5.,float(d[NUM[4]].max())),max(5.,float(d[NUM[4]].max())))
    st.caption('Illustrative quality thresholds: Good ≤20 ms and ≤1% loss; Moderate ≤35 ms and ≤3% loss, excluding Good; Poor otherwise.')
    st.caption('Confidence is uncalibrated. No live factory connection.')
if not isinstance(dates,(tuple,list)) or len(dates)!=2: st.info('Select both dates.'); st.stop()
q=np.select([(d[NUM[3]]<=20)&(d[NUM[4]]<=1),(d[NUM[3]]<=35)&(d[NUM[4]]<=3)],['Good','Moderate'],default='Poor')
mask=d.Machine_ID.isin(machines)&d.Datetime.dt.date.between(*dates)&(d[NUM[3]]<=latency)&(d[NUM[4]]<=loss)
if mode!='All': mask &= d.Operation_Mode.eq(mode)
if quality!='All': mask &= q==quality
v=d.loc[mask].copy()
if v.empty: st.warning('No observations match these filters. Expand the selection.'); st.stop()
a,b,c,e=st.columns(4); a.metric('Filtered observations',f'{len(v):,}'); b.metric('Machines',v.Machine_ID.nunique()); c.metric('Observed high efficiency',f'{v[TARGET].eq("High").mean():.1%}'); e.metric('Held-out test accuracy',f'{metrics["accuracy"]:.2%}')
st.caption('Historical charts use observed labels; model metrics use the full chronological test partition, regardless of filters.')

if page in ['Efficiency Prediction','Explainable AI']:
    st.subheader('Operating snapshot')
    machine=st.selectbox('Inspect machine',sorted(v.Machine_ID.unique()))
    base=v[v.Machine_ID==machine].iloc[-1]
    history=d[(d.Machine_ID==machine)&(d.index<base.name)].tail(5)
    prior=history[NUM[:2]].mean() if len(history) else pd.Series(dtype=float)
    row={'Machine_ID':machine,'Operation_Mode':st.selectbox('Scenario operating mode',MODES,index=MODES.index(base.Operation_Mode),key=f'mode-{base.name}')}
    st.caption(f'Baseline: {base.Datetime} · sliders simulate a replacement for this recorded snapshot, using its preceding machine history.')
    with st.expander('Adjust sensor, production and network metrics',expanded=page=='Efficiency Prediction'):
        cols=st.columns(3)
        for i,(name,label,(lo,hi,step)) in enumerate(zip(NUM,LABELS,BOUNDS)):
            value=float(base[name]); row[name]=cols[i%3].slider(label,min(lo,value),max(hi,value),value,step,key=f'{name}-{base.name}')
    p=predict(row,prior,model,scaler); k=int(p.argmax()); label=model.classes_[k]; conf=float(p[k]); threshold=st.slider('Human review confidence threshold',0.5,1.,.8,.01)
    if page=='Efficiency Prediction':
        left,right=st.columns(2)
        with left:
            st.markdown(f'### Predicted efficiency: :{"green" if label=="High" else "orange" if label=="Medium" else "red"}[{label}]')
            fig=go.Figure(go.Indicator(mode='gauge+number',value=100*conf,number={'suffix':'%'},title={'text':'Model confidence'},gauge={'axis':{'range':[0,100]},'bar':{'color':COLORS[label]},'steps':[{'range':[0,100],'color':'#243651'}],'threshold':{'value':threshold*100,'line':{'color':'white','width':3}}})); chart(fig)
        with right:
            probs=pd.DataFrame({'Class':model.classes_,'Probability (%)':p*100}); chart(px.bar(probs,x='Class',y='Probability (%)',color='Class',color_discrete_map=COLORS,title='Class probabilities',range_y=[0,100]))
        if conf<threshold: st.warning('Low confidence: operator review recommended.')
        else: st.info('Advisory prediction only. Review actual machine conditions before action.')
        chart(px.pie(v,names=TARGET,color=TARGET,color_discrete_map=COLORS,hole=.65,title='Observed efficiency distribution'))
    else:
        st.subheader('Global feature importance')
        t=importance.assign(Label=importance.Feature.map(lambda x:NAMES.get(x,x))).sort_values('Importance')
        chart(px.bar(t,x='Importance',y='Label',orientation='h',title='Held-out permutation importance · macro-F1 decrease'))
        st.subheader('Why did the prediction change?')
        changes=[]
        baseline=predict(base.to_dict(),prior,model,scaler)
        for name in NUM:
            altered=row.copy(); altered[name]=float(base[name]); restored=predict(altered,prior,model,scaler)[k]
            changes.append({'Metric':NAMES[name],'Probability change (pp)':100*(p[k]-restored)})
        altered=row.copy(); altered['Operation_Mode']=base.Operation_Mode
        changes.append({'Metric':'Operation mode','Probability change (pp)':100*(p[k]-predict(altered,prior,model,scaler)[k])})
        st.write(f'Baseline class: **{model.classes_[baseline.argmax()]}** → Scenario class: **{label}**. Scenario probability for {label}: {p[k]:.1%}; baseline: {baseline[k]:.1%}.')
        chart(px.bar(pd.DataFrame(changes).sort_values('Probability change (pp)'),x='Probability change (pp)',y='Metric',orientation='h',title=f'One-input-at-a-time sensitivity for {label}'))
        st.caption('Positive values support the scenario class relative to restoring that input. Zero changes are expected when sliders match baseline. Effects are not additive or causal; this is not SHAP.')
        test=d[d.Partition=='Test']; st.subheader('Model validation'); st.write(f'Validation macro-F1: {metrics["val"]:.2%} | Test macro-F1: {metrics["f1"]:.2%}')
        cm=confusion_matrix(test[TARGET],test.Prediction,labels=CLASSES); chart(px.imshow(cm,x=CLASSES,y=CLASSES,text_auto=True,labels={'x':'Predicted','y':'Actual'},title='Chronological test confusion matrix'))
        st.dataframe(pd.DataFrame(classification_report(test[TARGET],test.Prediction,labels=CLASSES,output_dict=True,zero_division=0)).T)
elif page=='Machine-Level Insights':
    st.subheader('Machine fleet profiles'); chart(composition(v,'Machine_ID'))
    m=st.selectbox('Machine detail',sorted(v.Machine_ID.unique())); sub=v[v.Machine_ID==m].copy(); sub['Day']=sub.Datetime.dt.floor('D'); chart(composition(sub,'Day'))
    metric=st.selectbox('Historical measurement',NUM,format_func=lambda x:NAMES[x]); chart(px.line(sub,x='Datetime',y=metric,title=f'{m} · {NAMES[metric]}'))
    st.dataframe(sub[['Datetime','Operation_Mode',TARGET,'Prediction','Confidence']].sort_values('Datetime',ascending=False),hide_index=True)
else:
    st.subheader('Operational performance'); chart(composition(v,'Operation_Mode'))
    left,right=st.columns(2)
    with left: chart(px.box(v,x=TARGET,y=NUM[3],color=TARGET,color_discrete_map=COLORS,title='Network latency by efficiency'))
    with right: chart(px.box(v,x=TARGET,y=NUM[8],color=TARGET,color_discrete_map=COLORS,title='Error rate by efficiency'))
    groups={c:'Sensor / energy' for c in [*NUM[:3],*DER[3:]]} | {c:'Network' for c in [NUM[3],NUM[4],DER[2]]} | {c:'Production / quality' for c in [*NUM[5:],*DER[:2]]}
    t=importance.assign(Group=importance.Feature.map(groups).fillna('Operation mode'))
    chart(px.bar(t,x='Importance',y='Feature',color='Group',orientation='h',title='Network versus sensor and production importance'))
    st.caption('Individual permutation scores are not causal effects or group ablation results.')
    sample=v.sample(min(5000,len(v)),random_state=42); chart(px.scatter(sample,x=NUM[6],y=NUM[8],color=TARGET,color_discrete_map=COLORS,title='Production speed versus error rate'))
    st.dataframe(v.groupby('Operation_Mode')[NUM].mean(),use_container_width=True)
st.download_button('Download filtered observations',v.to_csv(index=False).encode(),'filtered_manufacturing.csv','text/csv')
st.caption('Research prototype | Labels may encode production rules. No independent forecasting, calibrated certainty or verified 6G deployment is claimed.')
