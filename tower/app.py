import streamlit as st
from tower import Tower, SITES, ARTIFACTS, ROOT, DOCS
st.set_page_config(page_title='Tower Site Assistant',page_icon='📡',layout='wide')
st.title('Tower Site Assistant'); st.caption('JazzWorld • Module 8 | Fictional training data • Read-only')
@st.cache_resource
def engine(): return Tower()
with st.sidebar:
    st.header('Investigation context')
    site=st.selectbox('Site', ['']+[s['site_id'] for s in SITES])
    options={ 'No attachment':'' , **{a['artifact_id']+' · '+a['category']:a['artifact_id'] for a in ARTIFACTS}}
    aid=options[st.selectbox('Supplied visual artifact',list(options))]
    if aid: st.image(str(ROOT/next(a['file_path'] for a in ARTIFACTS if a['artifact_id']==aid)))
    st.warning('No live telemetry or equipment control. Not an operational guide.')
a,b,c=st.columns(3); a.metric('Knowledge sections',len(DOCS)); b.metric('Fictional sites',len(SITES)); c.metric('Visual artifacts',len(ARTIFACTS))
if 'history' not in st.session_state: st.session_state.history=[]
for item in st.session_state.history:
    with st.chat_message('user'): st.write(item['question']); st.caption(item['context'])
    with st.chat_message('assistant'):
        st.markdown(item['answer']);
        with st.expander('Tool execution and evidence'): st.json(item['trace'])
        for x in item['trace']:
            if x['tool']=='image_analysis':
                import json
                try:
                    p=json.loads(x['result']).get('file_path');
                    if p: st.image(str(ROOT/p),width=450)
                except (ValueError,TypeError): pass
q=st.chat_input('Ask about a warning, procedure or site history')
if q:
    with st.spinner('Retrieving evidence and selecting tools...'):
        try:
            r=engine().ask(q,site,aid); st.session_state.history.append({'question':q,'context':f'{site or "No site"} | {aid or "No image"}',**r}); st.rerun()
        except Exception as e: st.error(f'{type(e).__name__}: {e}')
with st.expander('Evaluation results'):
    import pandas as pd
    for name in ['retrieval_comparison.csv','actual_results.csv']:
        p=ROOT/'evaluation'/name
        if p.exists(): st.dataframe(pd.read_csv(p))
        else: st.caption(f'{name}: not generated yet. Run evaluation notebook cells.')
