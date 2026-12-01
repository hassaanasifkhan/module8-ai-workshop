import os, importlib
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parent
load_dotenv(ROOT/'.env')
st.set_page_config(page_title="Module 8 | AI Workshop",layout="wide")
st.title("Module 8 — RAG & AI Agents")
st.caption("Fictional training data • Read-only • Independent requests")
for key in ('GOOGLE_API_KEY','MODULE8_CHAT_MODEL','MODULE8_EMBEDDING_MODEL'):
    try:
        if key in st.secrets: os.environ[key]=str(st.secrets[key])
    except (FileNotFoundError,KeyError): pass
if not os.getenv('GOOGLE_API_KEY'):
    st.warning('Configure GOOGLE_API_KEY in Streamlit Secrets or local .env.')
    st.stop()
mode=st.sidebar.radio('Hands-on exercise',['1 · Basic RAG','2 · Advanced RAG','3 · Multimodal RAG','4 · Roaming agent','5 · Tower site assistant'])
@st.cache_resource
def load_engine(name): return importlib.import_module(name)
@st.cache_resource
def tower_engine(): return load_engine('tower.tower').Tower()
site=artifact=''; bill=False
if mode.startswith('5'):
    t=load_engine('tower.tower')
    site=st.sidebar.selectbox('Site',['']+[s['site_id'] for s in t.SITES])
    artifact=st.sidebar.selectbox('Visual artifact',['']+[a['artifact_id'] for a in t.ARTIFACTS])
    if artifact: st.sidebar.image(str(t.ROOT/t.ART[artifact]['file_path']))
    st.sidebar.warning('No live telemetry or equipment control.')
    with st.expander('Evaluation'):
        import pandas as pd
        st.dataframe(pd.read_csv(t.ROOT/'evaluation/test_cases.csv'))
        for name in ['actual_results.csv','retrieval_comparison.csv']:
            f=t.ROOT/'evaluation'/name
            if f.exists(): st.dataframe(pd.read_csv(f))
            else: st.caption(name+': not yet generated')
elif mode.startswith(('3','4')):
    bill=st.sidebar.checkbox('Attach fictional billing screenshot')
    if bill: st.sidebar.image(str(ROOT/'roaming/data/billing_screenshot.png'))
    st.caption('Tariff index uses verified cached transcription; original images are inspected live when requested.')
examples={'1':'How many annual leaves do I get?','2':'What is the price of RB-7D-1GB?','3':'What is the price of RB-5D-2GB and where is it valid?','4':'Is roaming enabled for TRAIN-0042?','5':'What does A-17 mean on NS-200 equipment?'}
with st.form('question'):
    q=st.text_area('Question',value=examples[mode[0]],key='q'+mode[0]); submit=st.form_submit_button('Ask assistant')
if submit and q.strip():
    try:
        with st.spinner('Retrieving evidence…'):
            images={}
            if mode.startswith('1'):
                answer,docs=load_engine('basic.engine').ask_question(q); trace=[{'text':d.page_content,'source':d.metadata.get('source')} for d in docs]
            elif mode.startswith('5'):
                r=tower_engine().ask(q,site,artifact); answer,trace=r['answer'],r['trace']
                import json
                for item in trace:
                    if item['tool']=='image_analysis':
                        try:
                            x=json.loads(item['result']); images[x['artifact_id']]=t.ROOT/x['file_path']
                        except (ValueError,KeyError,TypeError): pass
            else:
                r=load_engine('roaming.engine')
                if mode.startswith('2'): answer,trace=r.ask(q)
                elif mode.startswith('3'): answer,trace,images=r.multimodal_ask(q,str(ROOT/'roaming/data/billing_screenshot.png') if bill else None)
                else: answer,trace=r.run_agent(q,bill)
        st.markdown(answer)
        with st.expander('Evidence and tool execution trace'): st.json(trace)
        for label,path in images.items(): st.image(str(path),caption=label)
    except Exception as e:
        st.error('Request failed: '+type(e).__name__+'. Check model access, quota and Cloud logs.'); print(type(e).__name__)
