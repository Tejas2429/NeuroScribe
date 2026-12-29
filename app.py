import base64
import io
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

API = 'http://127.0.0.1:8000'
st.set_page_config(page_title='NeuroScribe', page_icon='✳️', layout='wide', initial_sidebar_state='expanded')


@st.cache_data(show_spinner=False)
def completed_evaluation(run_id):
    response = requests.get(f'{API}/runs/{run_id}/evaluation',timeout=90)
    response.raise_for_status()
    return response.json()


def request(method, path, **kwargs):
    response = requests.request(method,API+path,timeout=kwargs.pop('timeout',20),**kwargs)
    response.raise_for_status()
    return response.json()


def format_run(run):
    config = run['config']
    return f"{config.get('dataset','digits').upper()} · {config['model'].upper()} · {run['id']}"


st.markdown('''
<style>
html, body, [class*="css"], [data-testid="stAppViewContainer"] {font-family:'Segoe UI',sans-serif;}
[data-testid="stAppViewContainer"] {background:#f6f7f4;color:#1a302f;}
[data-testid="stHeader"] {background:rgba(246,247,244,.95);}
[data-testid="stSidebar"] {background:#173c3a;color:#edf8f2;}
[data-testid="stSidebar"] * {color:#edf8f2;}
[data-testid="stSidebar"] [data-baseweb="select"] * {color:#183634;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {color:#b9d1ca;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {line-height:1.5;}
.block-container {max-width:1350px;padding-top:2.2rem;padding-bottom:4rem;}
h1,h2,h3 {font-family:'Segoe UI',sans-serif!important;letter-spacing:-.035em;color:#173634;}
h1 {font-weight:800!important;}
.brand {font-family:'Segoe UI',sans-serif;font-size:1.55rem;font-weight:800;letter-spacing:-.06em;line-height:1.1;color:#fff;}
.brand-mark {display:inline-flex;align-items:center;justify-content:center;background:#b9e6ce;color:#173c3a!important;border-radius:11px;width:37px;height:37px;margin-right:9px;font-size:21px;}
.brand-sub {font-size:.71rem;letter-spacing:.13em;text-transform:uppercase;color:#b9d1ca!important;margin:10px 0 28px;}
.eyebrow {text-transform:uppercase;letter-spacing:.16em;font-size:.69rem;font-weight:700;color:#4d7a6e;margin-bottom:.55rem;}
.hero {background:#e4f1e9;border:1px solid #d4e7da;border-radius:20px;padding:28px 32px;margin:0 0 22px;}
.hero h1 {font-size:2.5rem;line-height:1.12;margin:0 0 .5rem;}
.hero p {font-size:1rem;color:#47645b;margin:0;max-width:730px;line-height:1.5;}
.section-kicker {text-transform:uppercase;letter-spacing:.14em;font-size:.67rem;font-weight:700;color:#639283;margin:.9rem 0 .25rem;}
.intro {font-size:1rem;color:#5a716b;line-height:1.5;margin-top:-.35rem;margin-bottom:1.15rem;}
.hint {background:#ecf3ef;border:1px solid #d7e8dd;border-radius:13px;color:#42675a;padding:13px 16px;font-size:.9rem;line-height:1.5;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e2eae4;border-radius:16px;padding:16px 18px;box-shadow:0 4px 18px rgba(24,61,50,.035);}
div[data-testid="stMetricLabel"] {color:#6c817a;font-size:.75rem;text-transform:uppercase;letter-spacing:.06em;}
div[data-testid="stMetricValue"] {font-family:'Segoe UI',sans-serif;font-size:1.7rem;color:#173c3a;}
div.stButton > button[kind="primary"] {background:#166e56;border-color:#166e56;border-radius:10px;font-weight:700;}
div.stButton > button[kind="primary"]:hover {background:#105941;border-color:#105941;}
div.stButton > button {border-radius:10px;}
[data-testid="stSidebar"] div.stButton > button {color:#173c3a;background:#c8ead7;border:none;}
[data-testid="stSidebar"] div.stButton > button p {color:#173c3a;}
div[data-testid="stExpander"] {background:#fff;border:1px solid #e1ebe3;border-radius:12px;}
@media(max-width:700px) {.hero {padding:22px}.hero h1 {font-size:1.95rem}.block-container {padding-top:1rem;}}
</style>
''',unsafe_allow_html=True)

try:
    request('GET','/health',timeout=3)
    runs = request('GET','/runs',timeout=10)
except requests.RequestException:
    st.error('NeuroScribe cannot reach its local training service. Start the project with start.ps1 and refresh this page.')
    st.stop()

completed = [r for r in runs if r['status']=='completed' and r['metrics']]
mnist = [r for r in completed if r['config'].get('dataset')=='mnist']
recommended = max(mnist,key=lambda r:r['metrics']['val_accuracy']) if mnist else (completed[0] if completed else None)

with st.sidebar:
    st.markdown('<div class="brand"><span class="brand-mark">✳</span>NeuroScribe</div><div class="brand-sub">Handwriting intelligence lab</div>',unsafe_allow_html=True)
    page = st.radio('Explore',['Drawing studio','Text recognition','Experiments','Model evaluation','Reports'],label_visibility='collapsed')
    st.markdown('---')
    st.caption('ACTIVE MODEL')
    if completed:
        chosen = st.selectbox('Select a completed model',completed,index=completed.index(recommended),format_func=format_run,label_visibility='collapsed')
        st.caption(f"{chosen['metrics']['val_accuracy']:.1%} validation accuracy · {chosen['config'].get('dataset','digits').upper()}")
    else:
        chosen = None
        st.caption('Train an experiment to select a model.')
    st.markdown('---')
    st.caption('Runs locally on your computer. No paid API is required.')
    if st.button('↻  Refresh data',use_container_width=True): st.rerun()

if page=='Drawing studio':
    st.markdown('<div class="hero"><div class="eyebrow">YOUR HANDWRITING LAB</div><h1>Make your mark.</h1><p>Draw a digit and see how your neural network interprets it. Save a label to build your own evaluation set.</p></div>',unsafe_allow_html=True)
    if not chosen:
        st.info('Start an experiment from the Experiments page before using the drawing studio.')
        st.stop()
    left,right = st.columns([1,1.25],gap='large')
    with left:
        st.markdown('<div class="section-kicker">01 / INPUT</div>',unsafe_allow_html=True)
        st.subheader('Draw a digit')
        st.caption('Use white ink on the black canvas. Draw one large number from 0 to 9.')
        canvas = st_canvas(stroke_width=22,stroke_color='#ffffff',background_color='#000000',height=280,width=280,drawing_mode='freedraw',key='digit_canvas')
        st.caption('Use the trash icon below the canvas to start over.')
        if st.button('Recognize digit  →',type='primary',use_container_width=True):
            if canvas.image_data is None:
                st.warning('Draw a digit before predicting.')
            else:
                buf = io.BytesIO()
                Image.fromarray(canvas.image_data.astype('uint8')).convert('RGB').save(buf,format='PNG')
                encoded = base64.b64encode(buf.getvalue()).decode('ascii')
                try:
                    result = request('POST',f"/runs/{chosen['id']}/predict-drawing",json={'image_base64':encoded})
                    st.session_state['drawing_result'] = {'run_id':chosen['id'],'image':encoded,'result':result}
                    st.session_state['digit_label'] = None
                except requests.RequestException as exc:
                    detail = exc.response.json().get('detail','Could not predict the drawing.') if exc.response is not None else str(exc)
                    st.warning(detail)
    with right:
        st.markdown('<div class="section-kicker">02 / PREDICTION</div>',unsafe_allow_html=True)
        st.subheader('What the model sees')
        st.caption(f"Using {chosen['config'].get('dataset','digits').upper()} · {chosen['config']['model'].upper()} · {chosen['id']}")
        saved = st.session_state.get('drawing_result')
        if saved and saved['run_id']==chosen['id']:
            result = saved['result']
            a,b = st.columns([1,1])
            with a: st.metric('Predicted digit',result['prediction'])
            with b: st.metric('Model confidence',f"{result['confidence']:.1%}")
            st.caption('Confidence is a model score, not a guarantee of correctness.')
            st.image(np.uint8(np.array(result['processed_image'])*255/16),width=120,caption='Processed model input')
            st.bar_chart(pd.DataFrame({'Probability':result['probabilities']},index=[str(i) for i in range(10)]),height=180)
            st.markdown('**Help evaluate this model**')
            label = st.selectbox('The digit I intended to draw',list(range(10)),index=None,placeholder='Choose the correct digit',key='digit_label')
            if st.button('Save labeled drawing',use_container_width=True,disabled=label is None):
                try:
                    item = request('POST','/drawings',json={'run_id':chosen['id'],'label':int(label),'image_base64':saved['image']})
                    del st.session_state['drawing_result']
                    st.success(f"Saved drawing {item['id']}. Find it under Model evaluation.")
                except requests.RequestException as exc: st.error(str(exc))
        else:
            st.markdown('<div class="hint">Your prediction, confidence and processed image will appear here after you draw and select <b>Recognize digit</b>.</div>',unsafe_allow_html=True)
        st.caption('Saved drawings are used for evaluation only and are not added to training data.')

elif page=='Text recognition':
    def clear_text_result():
        st.session_state.pop('ocr_result', None)
    st.markdown('<div class="hero"><div class="eyebrow">LETTERS / WORDS / NUMBERS</div><h1>Read what you write.</h1><p>Recognize a handwritten text line or extract English text from an image using a local OCR model.</p></div>',unsafe_allow_html=True)
    try:
        ocr_status = request('GET','/ocr/status',timeout=5)
    except requests.RequestException as exc:
        st.error('Could not check the OCR service: '+str(exc)); st.stop()
    model_options=['Handwriting (TrOCR)', 'Single handwritten word (SimpleHTR)', 'Standard text (EasyOCR)']
    if ocr_status.get('finetuned_ready'):model_options.insert(1,'Fine-tuned handwritten words')
    engine = st.selectbox('Recognition model', model_options, help='TrOCR reads one line. SimpleHTR reads one cropped word. EasyOCR supports multiple regions in uploaded images.',on_change=clear_text_result)
    handwriting = engine in ('Handwriting (TrOCR)','Fine-tuned handwritten words')
    word_model = engine == 'Single handwritten word (SimpleHTR)'
    if handwriting and not ocr_status.get('handwriting_ready'):
        st.warning('The handwriting model is not installed. Run setup-handwriting.ps1 as described in README.md.'); st.stop()
    if word_model and not ocr_status.get('word_model_ready'):
        st.warning('The single-word model is not installed. Run setup-word-ocr.ps1 as described in README.md.'); st.stop()
    if not handwriting and not word_model and (not ocr_status['library_installed'] or not ocr_status['models_ready']):
        st.warning('The standard text model is not installed. See the Text recognition setup in README.md.'); st.stop()
    source = st.radio('Choose input',['Draw a text line','Upload an image'],horizontal=True,on_change=clear_text_result)
    character_set = 'Mixed text' if handwriting or word_model else st.selectbox('Expected characters', ['Mixed text', 'Letters only', 'Numbers only'], help='Choose letters or numbers only if the input contains no other characters. This can reduce confusing substitutions but may also discard characters.',on_change=clear_text_result)
    if handwriting: st.caption('Use one horizontal line per image. The handwriting model may invent or change characters; review its output carefully.')
    if engine=='Fine-tuned handwritten words':st.caption('One word per image. This mode may discard extra predicted words. Trained on classroom word crops; accuracy on new writers, names and numbers may differ.')
    if word_model: st.caption('Draw or upload exactly one cropped word. This fast model may make fewer character errors but can still misread entire words or names.')
    st.caption('Best for clear, separated English letters and numbers. Cursive, overlapping characters and unusual handwriting may be misread.')
    encoded = None
    if source=='Draw a text line':
        st.write('Write a letter, word, name or number in one horizontal line.')
        writing = st_canvas(stroke_width=5,stroke_color='#111111',background_color='#ffffff',height=180,width=600,drawing_mode='freedraw',key='text_canvas')
        st.caption('Use the trash icon beneath the canvas to clear it.')
        if writing.image_data is not None:
            buf=io.BytesIO()
            Image.fromarray(writing.image_data.astype('uint8')).convert('RGB').save(buf,format='PNG')
            encoded=base64.b64encode(buf.getvalue()).decode('ascii')
    else:
        upload=st.file_uploader('Upload a PNG or JPEG',type=['png','jpg','jpeg'],help='Images remain on this computer. Maximum file size: 5 MB.')
        if upload is not None:
            raw=upload.getvalue()
            if len(raw)>5_000_000: st.warning('Choose an image under 5 MB.')
            else:
                encoded=base64.b64encode(raw).decode('ascii')
                st.image(raw,caption='Image to recognize',use_column_width='auto')
    if st.button('Recognize text  →',type='primary'):
        st.session_state.pop('ocr_result', None)
        if not encoded: st.warning('Draw text or select an image first.')
        else:
            try:
                with st.spinner('Reading text locally on your CPU. The first request can take longer...'):
                    selected_engine='finetuned' if engine=='Fine-tuned handwritten words' else ('word' if word_model else ('handwriting' if handwriting else 'easyocr'))
                    result=request('POST','/ocr/recognize',json={'image_base64':encoded,'source':'canvas' if source=='Draw a text line' else 'upload','character_set':{'Mixed text':'mixed','Letters only':'letters','Numbers only':'numbers'}[character_set],'engine':selected_engine},timeout=180)
                st.session_state['ocr_result']=result
            except requests.RequestException as exc:
                detail=exc.response.json().get('detail','Recognition failed.') if exc.response is not None else str(exc)
                st.error(detail)
    result=st.session_state.get('ocr_result')
    if result:
        st.markdown('<div class="section-kicker">RECOGNIZED TEXT</div>',unsafe_allow_html=True)
        if result['text']:
            st.text_area('Review or correct the result',value=result['text'],height=100)
            st.caption('Recognition is not guaranteed. Review spelling and names before using the result.')
            if result['segments']:
                with st.expander('Recognition details'):
                    for segment in result['segments']:
                        st.write(f"{segment['text']} · model score {segment['confidence']:.1%}")
        else: st.warning('No text detected. Try clearer writing, a larger image, or more space around the text.')

elif page=='Experiments':
    st.markdown('<div class="eyebrow">TRAIN / COMPARE / LEARN</div>',unsafe_allow_html=True)
    st.title('Experiments')
    st.markdown('<p class="intro">Train a neural network locally and compare its results with your previous runs.</p>',unsafe_allow_html=True)
    active = sum(r['status'] in ('running','queued') for r in runs)
    a,b,c = st.columns(3)
    with a: st.metric('Total runs',len(runs))
    with b: st.metric('Completed',len(completed))
    with c: st.metric('Queued or running',active)
    st.markdown('<div class="section-kicker">NEW RUN</div>',unsafe_allow_html=True)
    with st.expander('Configure a training experiment',expanded=not bool(runs)):
        a,b,c = st.columns(3)
        with a: dataset = st.selectbox('Dataset',['mnist','digits'],format_func=lambda x:'MNIST · 28 × 28' if x=='mnist' else 'Digits · 8 × 8')
        with b: model = st.selectbox('Architecture',['cnn','mlp'],format_func=lambda x:'CNN' if x=='cnn' else 'Dense network (MLP)')
        with c: epochs = st.slider('Epochs',1,50,5)
        a,b,c = st.columns(3)
        with a: train_limit = st.number_input('MNIST training images',1000,59000,6000,1000,disabled=dataset!='mnist')
        with b: lr = st.select_slider('Learning rate',options=[0.0001,0.0005,0.001,0.005,0.01],value=0.001)
        with c: seed = st.number_input('Random seed',0,100000,42)
        augmentation = st.checkbox('Augment MNIST training images',value=dataset=='mnist',disabled=dataset!='mnist',help='Small random rotations, shifts and scaling are applied only to training images.')
        if st.button('Start training  →',type='primary'):
            try:
                result = request('POST','/runs',json={'model':model,'dataset':dataset,'train_limit':train_limit,'epochs':epochs,'learning_rate':lr,'seed':seed,'augmentation':bool(augmentation and dataset=='mnist'),'drawing_preprocess':'center_mass_v1' if dataset=='mnist' else 'legacy'})
                st.success(f"Run {result['id']} was queued. Select Refresh data to track progress.")
            except requests.RequestException as exc: st.error(str(exc))
        st.caption('Experiments run one at a time on your CPU. Larger MNIST runs take longer.')
    st.markdown('<div class="section-kicker">RUN HISTORY</div>',unsafe_allow_html=True)
    if runs:
        rows=[]
        for r in runs:
            m,c = r['metrics'] or {},r['config']
            rows.append({'Run':r['id'],'Status':r['status'],'Dataset':c.get('dataset','digits').upper(),'Model':c['model'].upper(),'Images':m.get('train_samples'),'Augmented':c.get('augmentation',False),'Epochs':c['epochs'],'Validation accuracy':m.get('val_accuracy'),'Test accuracy':m.get('test_accuracy'),'Macro F1':m.get('test_macro_f1')})
        st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
        st.caption('Compare runs on the same dataset and split. Select model settings using validation results.')
        failed=[r for r in runs if r['status']=='failed']
        if failed:
            with st.expander('Failed run details'):
                for r in failed: st.error(f"{r['id']}: {r['error']}")
    else: st.info('No experiments yet. Configure your first run above.')

elif page=='Model evaluation':
    st.markdown('<div class="eyebrow">UNDERSTAND YOUR MODEL</div>',unsafe_allow_html=True)
    st.title('Model evaluation')
    st.markdown('<p class="intro">Explore performance, inspect mistakes and see how the selected model handles labeled drawings.</p>',unsafe_allow_html=True)
    if not chosen:
        st.info('Train a model first to unlock evaluation.'); st.stop()
    m=chosen['metrics']
    a,b,c = st.columns(3)
    with a: st.metric('Validation accuracy',f"{m['val_accuracy']:.1%}")
    with b: st.metric('Test accuracy',f"{m['test_accuracy']:.1%}")
    with c: st.metric('Test macro F1',f"{m['test_macro_f1']:.3f}")
    st.caption(f"Selected model: {format_run(chosen)} · {m['test_samples']:,} test images. Repeated test-set tuning can bias comparisons.")
    tabs = st.tabs(['Overview','Confusion & errors','Labeled drawings','Test sample'])
    with tabs[0]:
        st.subheader('Learning curves')
        if chosen['history']:
            history=pd.DataFrame(chosen['history']).set_index('epoch')
            a,b=st.columns(2)
            with a: st.caption('Training and validation loss'); st.line_chart(history[['train_loss','val_loss']])
            with b: st.caption('Validation accuracy'); st.line_chart(history[['val_accuracy']])
        else: st.info('No learning history was saved for this run.')
    with tabs[1]:
        try:
            data=completed_evaluation(chosen['id'])
            st.subheader('Confusion matrix')
            st.caption('Rows show the actual digit; columns show the prediction.')
            cells=[{'Actual':str(i),'Predicted':str(j),'Count':int(data['confusion_matrix'][i][j])} for i in range(10) for j in range(10)]
            chart=alt.Chart(pd.DataFrame(cells)).mark_rect().encode(x=alt.X('Predicted:O',sort=list('0123456789')),y=alt.Y('Actual:O',sort=list('0123456789')),color=alt.Color('Count:Q',scale=alt.Scale(scheme='tealblues')),tooltip=['Actual:O','Predicted:O','Count:Q'])
            st.altair_chart(chart.properties(height=330),use_container_width=True)
            with st.expander('Per-digit precision, recall and F1'):
                st.dataframe(pd.DataFrame(data['per_class']),hide_index=True,use_container_width=True)
            with st.expander('Inspect misclassified test images'):
                st.write(f"{data['error_count']:,} mistakes on the test set. Showing up to 30.")
                for item in data['errors']:
                    a,b=st.columns([1,5])
                    with a: st.image(np.uint8(np.array(item['image'])*255),width=90,clamp=True)
                    with b: st.write(f"Actual: **{item['actual']}** · Predicted: **{item['prediction']}** · Confidence: {item['confidence']:.1%} · Test index: {item['index']}")
        except requests.RequestException as exc: st.error('Could not calculate evaluation: '+str(exc))
    with tabs[2]:
        st.subheader('Your labeled drawings')
        st.caption('Up to the 500 most recent drawings are evaluated using the selected model. Labels are self-reported and drawings are not used for training.')
        try:
            drawing_eval=request('GET',f"/runs/{chosen['id']}/drawing-evaluation",timeout=60)
            drawings=drawing_eval['drawings']
            if drawings:
                st.metric('Correct on collected drawings',f"{drawing_eval['accuracy']:.1%}",help=f"{drawing_eval['correct']} correct out of {len(drawings)}")
                st.caption('A small or unrepresentative set does not establish real-world accuracy.')
                only_errors=st.checkbox('Show only incorrect drawings',value=True)
                for d in drawings:
                    if only_errors and d['label']==d['prediction']: continue
                    a,b=st.columns([1,5])
                    with a: st.image(base64.b64decode(d['image_base64']),width=90)
                    with b: st.write(f"Label: **{d['label']}** · Prediction: **{d['prediction']}** · Confidence: {d['confidence']:.1%}")
            else: st.info('No labeled drawings yet. Save one from the Drawing studio.')
        except requests.RequestException as exc: st.error(str(exc))
    with tabs[3]:
        st.subheader('Try a held-out test image')
        max_sample=9999 if chosen['config'].get('dataset','digits')=='mnist' else 359
        sample=st.number_input('Test sample index',0,max_sample,0)
        if st.button('Predict test sample'):
            try:
                result=request('GET',f"/runs/{chosen['id']}/predict/{sample}")
                a,b=st.columns([1,3])
                with a: st.image(np.uint8(np.array(result['image'])*255/16),width=160,clamp=True)
                with b:
                    st.metric('Predicted digit',result['prediction'])
                    st.write(f"Actual label: **{result['actual']}** · Confidence: {result['confidence']:.1%}")
                    st.bar_chart(pd.DataFrame({'Probability':result['probabilities']},index=[str(i) for i in range(10)]))
            except requests.RequestException as exc: st.error(str(exc))

else:
    st.markdown('<div class="eyebrow">AUTOMATE / COMPARE / SHARE</div>',unsafe_allow_html=True)
    st.title('Reports & workflows')
    st.markdown('<p class="intro">Compare MNIST experiments and review reports generated by your local workflows.</p>',unsafe_allow_html=True)
    st.markdown('<div class="hint"><b>MNIST comparison</b> trains an MLP and CNN on the same split, selects by validation accuracy and saves a Markdown report.</div>',unsafe_allow_html=True)
    st.write('')
    if st.button('Run MNIST comparison  →',type='primary'):
        try:
            result=request('POST','/comparisons',json={})
            st.success(f"Comparison {result['id']} was queued. Refresh data to check its progress.")
        except requests.RequestException as exc: st.error(str(exc))
    st.link_button('Open n8n workflows ↗','http://localhost:5678/home/workflows')
    st.markdown('<div class="section-kicker">SAVED COMPARISONS</div>',unsafe_allow_html=True)
    try:
        reports=request('GET','/comparisons',timeout=10)
        if not reports: st.info('No comparison reports yet.')
        for report in reports:
            with st.expander(f"{report['id']}  ·  {report['status'].capitalize()}"):
                if report['report']:
                    st.markdown(report['report'])
                    st.download_button('Download report',report['report'],file_name=f"comparison-{report['id']}.md",mime='text/markdown',key='download-'+report['id'])
                elif report['error']: st.error(report['error'])
                else: st.info('Waiting for experiments. Refresh data to check again.')
    except requests.RequestException as exc: st.error(str(exc))
    accuracy_reports = sorted((Path(__file__).resolve().parent/'data'/'reports').glob('accuracy-*.md'),reverse=True)
    if accuracy_reports:
        st.markdown('<div class="section-kicker">ACCURACY STUDIES</div>',unsafe_allow_html=True)
        for path in accuracy_reports:
            with st.expander(path.stem.replace('accuracy-','Baseline vs improved · ')):
                text = path.read_text(encoding='utf-8')
                st.markdown(text)
                st.download_button('Download accuracy study',text,file_name=path.name,mime='text/markdown',key='study-'+path.name)
