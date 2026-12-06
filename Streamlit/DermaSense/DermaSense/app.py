from pathlib import Path
from time import perf_counter
import hashlib
import os
import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
from core.model import LABELS, NAMES, HAM_SITE, prepare, classify, load_model, torch

st.set_page_config(page_title='DermaSense', layout='wide')
st.markdown('<div style="padding:1rem 1.4rem;background:#091e30;color:white;border-radius:12px;font-size:24px"><b style="color:#63ded5">◉ DermaSense</b>　 ·　Skin lesion analysis</div>',unsafe_allow_html=True)
page = st.radio('Workspace',['Prediction Dashboard','Model Performance','Research Overview','About DermaSense'],horizontal=True,label_visibility='collapsed')
st.title(page)
base = Path(__file__).resolve().parent
path = base/'models'/'best_ema.pth'
@st.cache_resource
def cached_model(stamp):
    torch.set_num_threads(max(1,min(int(os.getenv('DERMASENSE_THREADS','4')),os.cpu_count() or 1)))
    return load_model(path)

if page == 'Prediction Dashboard':
    left,right = st.columns(2)
    with left, st.container(border=True):
        st.subheader('Image & metadata')
        up = st.file_uploader('Dermoscopic image',type=['jpg','jpeg','png'])
        pixels = None
        if up:
            try:
                image = Image.open(up)
                if image.format not in ('JPEG','PNG') or image.width*image.height > 25_000_000:
                    raise ValueError()
                pixels = prepare(image)
                st.image(image.convert('RGB'),caption=f'{up.name} · {image.width} × {image.height}',width=260)
                with st.expander('Preprocessing preview'):
                    st.image(pixels.permute(1,2,0).numpy(),caption='Colour-corrected · 224 × 224')
            except Exception:
                st.error('Choose a readable JPG or PNG under 25 megapixels.')
        age = st.number_input('Age',0,120,value=None,placeholder='Unknown')
        sex = st.selectbox('Sex',['unknown','male','female'])
        site = st.selectbox('Anatomical site',['unknown',*HAM_SITE])
        tta = st.checkbox('Eight-view test-time augmentation',help='Averages eight views and takes longer than a single pass.')
        bundle = None
        if path.is_file():
            try:
                bundle = cached_model(path.stat().st_mtime_ns)
            except Exception as e:
                st.error(f'Could not load the ViT fusion checkpoint ({type(e).__name__}). Check its architecture and file integrity.')
        else:
            st.info('Place the ViT checkpoint at models/best_ema.pth to enable analysis.')
        key = (hashlib.sha256(up.getbuffer()).hexdigest() if up else None,age,sex,site,tta,path.stat().st_mtime_ns if path.exists() else None)
        if st.session_state.get('key') != key:
            st.session_state.pop('result',None)
            st.session_state.key = key
        if st.button('Analyse Image',type='primary',use_container_width=True,disabled=pixels is None or bundle is None):
            with st.spinner('Running ViT-B/16 inference…'):
                try:
                    start = perf_counter()
                    scores = classify(bundle,pixels,age,sex,site,tta)
                    st.session_state.result = scores,perf_counter()-start
                except Exception as e:
                    st.session_state.pop('result',None)
                    st.error(f'Inference failed ({type(e).__name__}). Check available memory and the model file.')
    with right, st.container(border=True):
        st.subheader('Prediction results')
        st.caption('ViT-B/16 · HAM10000 · '+(str(bundle[1]).upper() if bundle else 'Checkpoint unavailable'))
        if 'result' in st.session_state:
            scores,seconds = st.session_state.result
            winner = int(scores.argmax())
            st.metric(f'{NAMES[winner]} ({LABELS[winner]})',f'{scores[winner]:.2%}')
            st.write('Top three · '+' · '.join(f'{NAMES[i]} ({LABELS[i]})' for i in scores.argsort()[-3:][::-1]))
            for i in scores.argsort()[::-1]:
                st.progress(float(scores[i]),text=f'{NAMES[i]} ({LABELS[i]})　{scores[i]:.2%}')
            st.caption(f'Inference duration {seconds:.2f} s · Model probabilities are uncalibrated.')
        else:
            st.info('Upload a dermoscopic image to begin analysis.' if up is None else 'Awaiting analysis.')
            for label,name in zip(LABELS,NAMES): st.progress(0,text=f'{name} ({label})　—')
elif page == 'Model Performance':
    st.subheader('Held-out test results · eight-view evaluation')
    df = pd.DataFrame({'Model':['ConvNeXt V2-B','ViT-B/16','EfficientNetV2-S','Ensemble average'],'Accuracy':[84.67,84.38,84.67,86.72],'Macro F1':[76.07,77.19,73.42,78.91],'Balanced accuracy':[76.04,78.22,73.55,79.62]})
    metric = st.selectbox('Metric',df.columns[1:])
    st.plotly_chart(px.bar(df,x=metric,y='Model',orientation='h',range_x=[0,100],text=metric,color_discrete_sequence=['#008a83']),use_container_width=True)
    st.dataframe(df,hide_index=True)
    st.write('Whole-job elapsed time was 5.13 hours for combined ConvNeXt, about 3.2 hours for the imbalance study and about 2.7 hours for the optimised three-model job. The workloads differed.')
elif page == 'Research Overview':
    st.subheader('Classifying seven lesion categories under class imbalance')
    st.write('DermaSense studies how architecture, sampling and compute affect dermoscopic image classification on HAM10000. Lesion-level splitting keeps multiple views of one lesion together. Macro F1 and balanced accuracy give each category equal weight.')
    st.write('Baseline CNNs and hybrid feature fusion preceded ConvNeXt imbalance experiments, transformer and attention comparisons, and a multi-model evaluation. The averaged ensemble led test accuracy. ViT-B/16 achieved the highest macro F1 among the three optimised single models.')
    st.write('The application combines colour-corrected image features with age, sex and anatomical site. Missing values follow the notebook encoder.')
else:
    st.subheader('Punjab Engineering College, Chandigarh')
    st.write('Department of Computer Science and Engineering · Group 13 · 2026–2027')
    st.write('Harshit (23106057), Sahil (23106045), Vivek (23106035), Sujal (23106062). Supervised by Dr. Alka Jindal.')
    st.write('Dataset: HAM10000, Tschandl, Rosendahl and Kittler (2018). Built with PyTorch, timm, torchvision and Streamlit. Reference: DermaSense major project report, Chapters 3–6.')
st.warning('DermaSense is an academic research prototype for dermoscopic image classification. It is not a clinically validated diagnostic tool and must not be used as a substitute for professional medical evaluation. Seek professional evaluation for concerning lesions regardless of the prediction.')
