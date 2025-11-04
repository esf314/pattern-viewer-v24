import streamlit as st
import math
import numpy as np
from typing import Dict, Tuple

st.set_page_config(page_title='Pattern Viewer — V2.4', page_icon='🧭', layout='centered')
st.markdown("""<style>body, .stApp { background: #0c0f12; color: #e8eaed; } code { background: #151920; color: #e8eaed; } .block-container { padding-top: 1.2rem; }</style>""", unsafe_allow_html=True)

DEFAULT_PERM = [0,13,32,5,24,17,2,29,8,21,34,3,26,11,20,7,30,15,4,33,10,27,12,25,6,31,16,9,28,19,14,1,18,35,22,23,36]
CLUSTERS = {
    'C1':[0,1,2,3,4],'C2':[5,6,7,8,9],'C3':[10,11,12,13,14],'C4':[15,16,17,18,19],
    'C5':[20,21,22,23,24],'C6':[25,26,27,28],'C7':[29,30,31,32],'C8':[33,34,35,36]
}
CLUSTER_RING = ['C1','C2','C3','C4','C5','C6','C7','C8']

def cluster_neighbors(cid: str) -> Tuple[str,str]:
    idx = CLUSTER_RING.index(cid)
    return CLUSTER_RING[(idx-1)%len(CLUSTER_RING)], CLUSTER_RING[(idx+1)%len(CLUSTER_RING)]

def element_cluster(x:int)->str:
    for cid,m in CLUSTERS.items():
        if x in m: return cid
    return '?'

def guide_of(cid:str)->int:
    m = CLUSTERS[cid]; return m[len(m)//2]

def make_circular_order(mode:str, custom_perm:list)->list:
    if mode=='Sequencial': return list(range(37))
    if custom_perm and len(custom_perm)==37 and sorted(custom_perm)==list(range(37)): return custom_perm
    return DEFAULT_PERM

def idx_in_circle(circle:list,x:int)->int:
    return circle.index(x)

def orbitals(circle:list, center:int, k_each_side:int=4)->list:
    n=len(circle); ci=idx_in_circle(circle, center)
    left_idx=[(ci-i)%n for i in range(1,k_each_side+1)]
    right_idx=[(ci+i)%n for i in range(1,k_each_side+1)]
    left_vals=[circle[i] for i in reversed(left_idx)]
    right_vals=[circle[i] for i in right_idx]
    return left_vals+[center]+right_vals

def recency_weights(n:int, half_life:int=10):
    if n<=0: return np.array([])
    decay = math.log(2)/max(half_life,1)
    raw = np.array([math.exp(-decay*(n-1-i)) for i in range(n)])
    s = raw.sum()
    if s>0: raw /= s
    return raw

def cluster_counts(seq:list)->Dict[str,int]:
    d={cid:0 for cid in CLUSTERS}
    for x in seq:
        cid=element_cluster(x)
        if cid in d: d[cid]+=1
    return d

def neighbor_coherence(active_counts:Dict[str,int])->float:
    tot=0.0; pairs=0
    for cid in CLUSTERS.keys():
        left,right = cluster_neighbors(cid)
        base = active_counts[cid]
        tot += 0.5*((active_counts[left]+active_counts[right])/2.0) + 0.5*base
        pairs += 1
    if pairs==0: return 0.0
    maxc = max(active_counts.values()) if active_counts else 1
    denom = pairs * max(1,maxc)
    return min(1.0, tot/denom) if denom>0 else 0.0

def alt_pressure(seq:list)->float:
    if len(seq)<2: return 0.0
    changes=0; total=0
    prev=element_cluster(seq[0])
    for x in seq[1:]:
        cur=element_cluster(x)
        if cur!='?' and prev!='?':
            if cur!=prev: changes+=1
            total+=1; prev=cur
    return changes/total if total>0 else 0.0

def sequence_pressure(seq:list)->float:
    if len(seq)<2: return 0.0
    stays=0; total=0
    prev=element_cluster(seq[0])
    for x in seq[1:]:
        cur=element_cluster(x)
        if cur!='?' and prev!='?':
            if cur==prev: stays+=1
            total+=1; prev=cur
    return stays/total if total>0 else 0.0

def expected_counts(n:int)->Dict[str,float]:
    total = sum(len(v) for v in CLUSTERS.values())
    return {cid: n*(len(CLUSTERS[cid])/total) for cid in CLUSTERS}

def std_counts(n:int)->Dict[str,float]:
    total = sum(len(v) for v in CLUSTERS.values()); res={}
    for cid in CLUSTERS:
        p = len(CLUSTERS[cid])/total
        var = n*p*(1-p); res[cid]=math.sqrt(max(var,1e-9))
    return res

def level1_confidence(seq:list, half_life:int, w_z:float, w_coh:float, w_alt:float, w_seq:float):
    n=len(seq)
    if n==0: return 0.0,{}
    w=recency_weights(n, half_life=half_life)
    counts=cluster_counts(seq)
    altp=alt_pressure(seq); seqp=sequence_pressure(seq)
    coherence=neighbor_coherence(counts)
    scale=n; wcounts={cid:0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid=element_cluster(x)
        if cid in wcounts: wcounts[cid]+=w[i]
    wcounts_scaled={cid:wcounts[cid]*scale for cid in wcounts}
    exp=expected_counts(n); std=std_counts(n)
    z_vals={cid: ( (wcounts_scaled[cid]-exp[cid])/std[cid] if std[cid]>1e-9 else 0.0 ) for cid in CLUSTERS}
    min_z = min(z_vals.values()) if z_vals else 0.0
    z_component = 1.0/(1.0+math.exp(min_z+0.5))
    alt_score=math.exp(-((altp-0.5)**2)/0.08)
    seq_score=math.exp(-((seqp-0.3)**2)/0.08)
    raw = w_z*z_component + w_coh*coherence + w_alt*alt_score + w_seq*seq_score
    raw = max(0.0, min(1.0, raw))
    return raw, {'z':z_component,'coh':coherence,'alt':altp,'seq':seqp}

def sector_convergence(seq:list)->float:
    K=min(12,len(seq))
    if K<3: return 0.0
    sub=seq[-K:]; cnt=cluster_counts(sub)
    score=0.0; pairs=0
    for cid in CLUSTERS:
        left,right = cluster_neighbors(cid)
        local = cnt[cid] + 0.6*(cnt[left]+cnt[right])/2.0
        score+=local; pairs+=1
    score /= max(1.0,K); score /= len(CLUSTERS)
    return max(0.0, min(1.0, score))

def proximity_component(seq:list, circle:list, focal_center:int, k_each_side:int=4)->float:
    if not seq: return 0.0
    window = set(orbitals(circle, focal_center, k_each_side))
    weights = recency_weights(len(seq), half_life=8)
    score=0.0
    for i,x in enumerate(seq):
        if x in window:
            di = abs(idx_in_circle(circle,x)-idx_in_circle(circle,focal_center))
            di = min(di, len(circle)-di)
            closeness = max(0.0, 1.0 - (di/5.0))
            score += weights[i]*closeness
    return min(1.0, score*3.0)

def star_scores(seq:list, circle:list, half_life:int):
    if not seq: return 0.0,0.0,None
    star = seq[-1]
    g1 = proximity_component(seq, circle, star, 4)
    cid = element_cluster(star)
    conv = sector_convergence(seq)
    L = min(10, len(seq)); sub = seq[-L:]
    hits = sum(1 for x in sub if element_cluster(x)==cid)
    eco = hits/max(1,L)
    g2 = max(0.0, min(1.0, 0.55*conv + 0.45*eco))
    return g1,g2,star

def anti_impulso_factor(seq:list)->float:
    K=min(16,len(seq))
    if K<6: return 1.0
    sub = seq[-K:]
    changes=0; total=0
    def cl(x):
        for cid,mem in CLUSTERS.items():
            if x in mem: return cid
        return '?'
    prev=cl(sub[0])
    for x in sub[1:]:
        cur=cl(x)
        if prev!='?' and cur!='?':
            if cur!=prev: changes+=1
            total+=1; prev=cur
    alt_local = changes/total if total>0 else 0.0
    cnt={cid:0 for cid in CLUSTERS}
    for x in sub:
        cid=cl(x)
        if cid in cnt: cnt[cid]+=1
    coh = neighbor_coherence(cnt)
    if alt_local>0.7 and coh<0.25: return 0.6
    if alt_local>0.6 and coh<0.2: return 0.7
    if alt_local>0.5 and coh<0.15: return 0.8
    return 1.0

def pick_focal_cluster_dynamic(seq:list, half_life:int)->str:
    if not seq: return 'C1'
    n=len(seq); w=recency_weights(n, half_life=half_life)
    wcounts={cid:0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid=element_cluster(x)
        if cid in wcounts: wcounts[cid]+=w[i]
    return max(wcounts, key=lambda c: wcounts[c])

def dynamic_focus_switch(current_focus:str, seq:list, circle:list, half_life:int)->Tuple[str,bool]:
    n=len(seq); w=recency_weights(n, half_life=half_life)
    counts={cid:0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid=element_cluster(x)
        if cid in counts: counts[cid]+=w[i]
    reinforced={}
    for cid in CLUSTERS:
        left,right = cluster_neighbors(cid)
        reinforced[cid] = counts[cid] + 0.6*(counts[left]+counts[right])/2.0
    cur_score = reinforced.get(current_focus, 0.0)
    contender = max(reinforced, key=lambda c: reinforced[c])
    cont_score = reinforced[contender]
    base_raw, _ = level1_confidence(seq, half_life, 0.35,0.30,0.20,0.15)
    anti = anti_impulso_factor(seq)
    cond1 = cont_score >= cur_score * 1.12
    cond2 = base_raw < 0.45
    cond3 = anti < 0.95
    if ((cond1 and cond2) or (cond1 and cond3) or (cond2 and cond3)) and (contender != current_focus):
        return contender, True
    return current_focus, False

def color_for_focus(num:int)->str:
    if num==0: return '#D4AF37'
    if num%2==1: return '#E74C3C'
    return '#FFFFFF'

if 'sequence' not in st.session_state: st.session_state.sequence = []
if 'focus_cluster' not in st.session_state: st.session_state.focus_cluster = 'C1'
if 'last_focus_center' not in st.session_state: st.session_state.last_focus_center = None

st.title('Pattern Viewer — V2.4')
st.caption('Ferramenta de análise de padrões (neutral).')

with st.expander('⚙️ Configurações', expanded=False):
    mode = st.selectbox('Modo de Órbita', ['Remapeado (setorizado)','Sequencial'], index=0)
    perm_txt = st.text_area('Permutação personalizada (37 números 0–36, separados por espaço). Opcional.', height=80, placeholder='Ex.: 0 13 32 5 ... 36')
    def parse_perm(s:str):
        s=s.strip()
        if not s: return None
        out=[]
        for tok in s.replace(',', ' ').split():
            try: v=int(tok); out.append(v)
            except: pass
        if len(out)==37 and sorted(out)==list(range(37)): return out
        return None
    custom_perm = parse_perm(perm_txt)
    half_life = st.slider('Meia-vida (recência)',4,20,10,1)
    w_z = st.slider('Peso: Sub/acima (z)',0.0,1.0,0.35,0.05)
    w_coh = st.slider('Peso: Coerência adjacente',0.0,1.0,0.30,0.05)
    w_alt = st.slider('Peso: Alternância',0.0,1.0,0.20,0.05)
    w_seq = st.slider('Peso: Sequência',0.0,1.0,0.15,0.05)
    ssum = max(1e-9, w_z+w_coh+w_alt+w_seq)
    w_z,w_coh,w_alt,w_seq = w_z/ssum,w_coh/ssum,w_alt/ssum,w_seq/ssum

st.markdown('### 1) Carregar base inicial')
bulk = st.text_area('Cole 20 a 50 valores (0–36), do mais antigo → mais recente:', height=120)
c1,c2 = st.columns(2)
with c1:
    if st.button('Carregar base'):
        vals=[]
        for tok in bulk.replace(',', ' ').split():
            try: v=int(tok);
            except: continue
            if 0<=v<=36: vals.append(v)
        if len(vals)<20: st.error('Insira pelo menos 20 valores (0–36).')
        else: st.session_state.sequence = vals[-max(40,20):]; st.success(f'Base carregada com {len(st.session_state.sequence)} valores.')
with c2:
    if st.button('Limpar tudo'):
        st.session_state.sequence = []; st.session_state.focus_cluster = 'C1'; st.session_state.last_focus_center = None; st.warning('Sequência limpa.')

st.markdown('---')
st.markdown('### 2) Inserir novo valor (rápido)')
new_val = st.text_input('Novo valor (0–36)', value='', max_chars=2)
if st.button('Adicionar valor'):
    try: v=int(new_val.strip())
    except: v=None
    if v is None or not (0<=v<=36): st.error('Digite um inteiro entre 0 e 36.')
    else: st.session_state.sequence.append(v); st.success(f'Adicionado: {v}'); st.experimental_rerun()

if st.session_state.sequence:
    st.markdown('**Sequência (mais recente primeiro):**')
    st.code(' '.join(str(x) for x in reversed(st.session_state.sequence)), language='text')

st.markdown('---')
st.markdown('### 3) Painel — Indicador Único Reforçado (Híbrido)')

seq = st.session_state.sequence
if len(seq)<5:
    st.info('Carregue a base (≥20) e/ou insira novos valores para ver a análise.')
else:
    circle = make_circular_order(mode, custom_perm)
    base_raw, components = level1_confidence(seq, half_life, w_z, w_coh, w_alt, w_seq)
    cur_cluster = st.session_state.focus_cluster or 'C1'
    suggested = pick_focal_cluster_dynamic(seq, half_life)
    new_cluster, changed = dynamic_focus_switch(cur_cluster, seq, circle, half_life)
    focus_cluster = new_cluster if changed else (cur_cluster if cur_cluster!='C1' else suggested)
    st.session_state.focus_cluster = focus_cluster
    focal_center = guide_of(focus_cluster)
    g1,g2,star = star_scores(seq, circle, half_life)
    anti = anti_impulso_factor(seq)
    conv = sector_convergence(seq)
    fused = (0.45*base_raw + 0.30*(0.55*g1 + 0.45*g2) + 0.15*conv)
    fused *= anti
    fused = max(0.0, min(1.0, fused))
    fused_pct = round(100.0*fused,1)
    def label_from_pct(p):
        if p>=82: return 'FORTE'
        if p>=62: return 'BOM'
        if p>=48: return 'REGULAR'
        return 'FRACO'
    def colored_focus_html(num:int)->str:
        color = color_for_focus(num); return f'<span style="color:{color}; font-weight:700;">{num}</span>'
    st.markdown(f'🎯 **Foco:** {colored_focus_html(focal_center)}', unsafe_allow_html=True)
    st.markdown(f'🔥 **Confiança Reforçada:** **{fused_pct}%** — {label_from_pct(fused_pct)}')
    if changed: st.info(f'Mudança de foco detectada → novo foco: {focal_center}')
    with st.expander('Motivos (opcional)', expanded=False):
        st.write(f'Anti-Impulso: fator {round(anti,2)} (1.0 = sem penalidade)')
        st.write('Componentes internos (resumo):')
        st.write(f'- Base setorial (0–1): {round(base_raw,3)}')
        st.write(f'- STAR (número mais recente): {star}')
        st.write(f'  • G1 (janela ±4 do STAR): {round(g1,3)}')
        st.write(f'  • G2 (confirmação prevista do STAR): {round(g2,3)}')
        st.write(f'- Convergência setorial: {round(conv,3)}')

st.markdown('---')
st.caption('Pattern Viewer — ferramenta de análise de padrões (neutral).')