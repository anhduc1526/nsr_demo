/* Layout-only views. Every displayed scalar comes from the existing trace. */
"use strict";
const mono=value=>`<span class="mono">${esc(value)}</span>`;
function revealHTML(html,a=.1,b=.25){return `<div class="research-reveal" data-motion="reveal" data-a="${a}" data-b="${b}" data-dy="0">${html}</div>`;}
function researchTokens(){return trace().encoding?.tokens?.[state.selected]||prop().input_text.match(/\[[^\]]+\]|[\w'-]+|[^\s\w]/g)||[];}
function vectorHTML(values,{count=4,color='var(--signal-positive)',interactive=false,key='dimension'}={}){
  return `<div class="research-vector" style="--vector-color:${color}">${values.slice(0,count).map((v,i)=>`<${interactive?'button':'span'} class="vector-coordinate ${interactive&&i===(state[key]||0)?'chosen':''}" ${interactive?`data-dimension="${i}" data-dimension-key="${key}" aria-label="Chọn chiều ${i+1}"`:''} title="${esc(v)}"><span class="coordinate-index">${i+1}</span><span>${Number(v).toFixed(2)}</span></${interactive?'button':'span'}>`).join('')}${values.length>count?'<span class="vector-ellipsis" title="Các chiều còn lại">…</span>':''}</div>`;
}
function flowTier(html,index,extra=''){return `<section class="sentence-tier tier-${index} ${extra}" data-tier="${index}">${html}</section>`;}
function connector(index,branches=1){return `<div class="tier-connection" aria-hidden="true" data-connection="${index}"><svg>${Array.from({length:branches},(_,i)=>`<path fill="none" stroke="var(--wire)" stroke-width="1" vector-effect="non-scaling-stroke" data-connector-path="${i}" data-motion="draw" data-a="${.18+index*.17+i*.012}" data-b="${.32+index*.17+i*.012}"/><g data-motion="follow" data-connector-packet="${i}" data-path="M0 0L1 1" data-a="${.24+index*.17+i*.012}" data-b="${.44+index*.17+i*.012}"><circle r="2.5" fill="var(--text)"/></g>`).join('')}</svg></div>`;}
function layoutResearchConnections(){
  const root=$('researchScene');if(!root||root.hidden)return;
  const layout=root.querySelector('.sentence-layout');if(!layout)return;
  const area=layout.getBoundingClientRect(),tiers=[...layout.querySelectorAll('.sentence-tier')];
  const anchors=tier=>{
    for(const selector of ['.token-unit','.token-outputs .research-reveal','.entity-pair>div','.hypothesis-columns>.research-reveal','.boundary-columns>div','.bert-operation','.encoder-input','.sentence-reading','.feature-operation','.feature-output','.schema-columns>div','.feature-object']){
      const elements=[...tier.querySelectorAll(selector)];if(elements.length)return elements.map(el=>el.getBoundingClientRect());
    }
    return [tier.getBoundingClientRect()];
  };
  layout.querySelectorAll('.tier-connection').forEach(connection=>{
    const n=Number(connection.dataset.connection),sources=anchors(tiers[n]),targets=anchors(tiers[n+1]),paths=[...connection.querySelectorAll('[data-connector-path]')],count=paths.length;
    const top=Math.min(...sources.map(r=>r.bottom))+4,bottom=Math.max(...targets.map(r=>r.top))-4,height=Math.max(1,bottom-top);
    connection.style.top=`${top-area.top}px`;connection.style.height=`${height}px`;
    const svg=connection.querySelector('svg');svg.setAttribute('viewBox',`0 0 ${area.width} ${height}`);svg.setAttribute('preserveAspectRatio','none');
    paths.forEach((path,j)=>{
      const source=sources[Math.min(j,sources.length-1)],target=targets[Math.min(j,targets.length-1)];
      const x0=(sources.length===1?source.left+source.width*(j+.5)/count:source.left+source.width/2)-area.left;
      const x1=(targets.length===1?target.left+target.width*(j+.5)/count:target.left+target.width/2)-area.left;
      const y0=source.bottom+4-top,y1=target.top-4-top,mid=(y0+y1)/2;
      const d=`M${x0} ${y0}C${x0} ${mid} ${x1} ${mid} ${x1} ${y1}`;path.setAttribute('d',d);connection.querySelector(`[data-connector-packet="${j}"]`).dataset.path=d;
    });
  });
}
function entityName(value,kind){return `<span class="entity-name ${kind==='head'?'entity-head':'entity-tail'}">${esc(value)}</span>`;}
function sentenceResearchScene(step){
  const t=trace(),e=t.evidence[evidenceIndex()],p=prop();let rows=[];
  if(step===0){
    rows=[flowTier(`<div class="sentence-reading">${markedHTML(e.marked)}</div>`,0),
      flowTier(revealHTML(`<div class="entity-pair"><div><span class="tier-label">${mono('[HEAD]')}</span>${entityName(e.head,'head')}</div><div><span class="tier-label">${mono('[TAIL]')}</span>${entityName(e.tail,'tail')}</div></div>`,.2,.45),1),
      flowTier(revealHTML(`<div class="relation-question">${entityName(e.head,'head')}<span class="question-edge">?</span>${entityName(e.tail,'tail')}</div>`,.6,.82),2)];
  }else if(step===1){
    const ri=t.relations.indexOf(p.relation);
    rows=[flowTier(`<div class="relation-options">${t.relations.map((r,i)=>`<button data-node="${evidenceIndex()*t.relations.length+i}" class="${ri===i?'selected':''}" title="${esc(r)}">${esc(nice(r))}</button>`).join('')}</div>`,0),
      flowTier(`<div class="hypothesis-columns">${[true,false].map(positive=>{const idx=counterpart(positive);return revealHTML(`<button class="hypothesis-column ${positive?'positive-branch':'negative-branch'}" data-node="${idx}"><span class="tier-label">${positive?'+ Khẳng định':'− Phủ định'}</span><span class="hypothesis-copy">${hypothesis(idx,true)}</span></button>`,positive?.22:.35,positive?.46:.6);}).join('')}</div>`,1),
      flowTier(revealHTML(`<div class="schema-columns">${[true,false].map(positive=>`<div><span class="tier-label">Schema ${mono(positive?'+':'−')}</span><div class="schema-preview">${esc(t.propositions[counterpart(positive)].schema)}</div></div>`).join('')}</div>`,.6,.8),2)];
  }else if(step===2){
    const tokens=researchTokens(),indices=t.encoding?.context_indices?.[state.selected]||tokens.map((_,i)=>i).slice(Math.max(0,tokens.indexOf('[HEAD]'))),shown=indices.slice(0,6);
    rows=[flowTier(`<div class="encoder-input"><span class="tier-label">Schema ${mono('[SEP]')} câu</span><div class="encoder-source" title="${esc(p.input_text)}">${esc(p.input_text)}</div></div>`,0),
      flowTier(`<div class="token-grid">${shown.map((index,j)=>revealHTML(`<button class="token-unit ${/HEAD/.test(tokens[index])?'entity-head':/TAIL/.test(tokens[index])?'entity-tail':''}" data-token="${index}" title="${esc(tokens[index])}">${esc(tokens[index])}</button>`,.08+j*.025,.22+j*.025)).join('')}</div>`,1),
      flowTier(revealHTML(`<div class="bert-operation"><strong>${t.backend==='checkpoint'?'BERT':'BERT · sơ đồ'}</strong><span>${t.backend==='checkpoint'?mono(t.encoding.hidden_size)+' chiều':'Mã hóa theo ngữ cảnh'}</span></div>`,.3,.48),2),
      flowTier(`<div class="token-grid token-outputs">${shown.map((index,j)=>{const values=t.encoding?.context_vectors?.[state.selected]?.[j]||featureVector('head').slice(j,j+4);return revealHTML(`<div><span class="token-output-name" title="${esc(tokens[index])}">${esc(tokens[index])}</span>${vectorHTML(values,{count:2,color:'var(--text)'})}</div>`,.57+j*.025,.73+j*.025);}).join('')}</div>`,3)];
  }else if(step===3){
    const focus=state.featureFocus,rel=focus==='relation',offset=rel?0:focus==='head'?2:4,raw=t.encoding?.boundary_vectors?.[state.selected],a=raw?.[offset]||featureVector(focus).slice(0,8),b=raw?.[offset+1]||featureVector(focus).slice(-8),color=focus==='head'?'var(--head)':focus==='tail'?'var(--tail)':'var(--text)';
    rows=[flowTier(`<div class="feature-tabs">${[{value:'head',label:'[HEAD]'},{value:'tail',label:'[TAIL]'},{value:'relation',label:'Schema'}].map(item=>`<button data-view-key="featureFocus" data-view-value="${item.value}" class="${focus===item.value?'selected':''}">${mono(item.label)}</button>`).join('')}</div><div class="feature-object" style="color:${color}">${esc(rel?nice(p.relation):focus==='head'?e.head:e.tail)}</div>`,0),
      flowTier(`<div class="boundary-columns"><div><span class="tier-label">${mono(rel?'[H]':focus==='head'?'[HEAD]':'[TAIL]')} · vị trí đầu</span>${vectorHTML(a,{color})}</div><div><span class="tier-label">${mono(rel?'[T]':focus==='head'?'[/HEAD]':'[/TAIL]')} · vị trí cuối</span>${vectorHTML(b,{color})}</div></div>`,1),
      flowTier(revealHTML(`<div class="feature-operation"><strong>${rel?'Relation':'EntityRep'}</strong><span class="mono">${rel?'[H ; T]':'[đầu ; cuối ; đầu × cuối ; đầu − cuối]'}</span></div>`,.28,.5),2),
      flowTier(revealHTML(`<div class="feature-output"><span class="tier-label">${rel?'Vector quan hệ':focus==='head'?'Vector HEAD':'Vector TAIL'}</span>${vectorHTML(featureVector(focus),{color})}</div>`,.62,.85),3)];
  }else{
    rows=[flowTier(`<div class="boundary-columns"><div><span class="tier-label">Quan hệ</span>${vectorHTML(featureVector('relation'))}</div><div><span class="tier-label">Cặp ${mono('[HEAD ; TAIL]')}</span>${vectorHTML(featureVector('entities'),{color:'var(--text)'})}</div></div>`,0),
      flowTier(`<div class="hypothesis-columns">${[true,false].map(positive=>revealHTML(`<div class="sign-operation ${positive?'positive-branch':'negative-branch'}"><strong class="mono">Sign (${positive?'+':'−'})</strong><span>Lọc · biến đổi · chuẩn hóa</span></div>`,positive?.18:.28,positive?.42:.52)).join('')}</div>`,1),
      flowTier(`<div class="hypothesis-columns">${[true,false].map(positive=>revealHTML(`<div class="${positive?'positive-branch':'negative-branch'}"><span class="tier-label">Vector mệnh đề ${mono('p'+(counterpart(positive)+1))}</span>${vectorHTML(t.vectors.local[counterpart(positive)],{color:positive?'var(--signal-positive)':'var(--signal-negative)'})}<span class="vector-composition">${mono('[Sign(quan hệ) ; Sign(cặp thực thể)]')}</span></div>`,positive?.58:.65,positive?.78:.85)).join('')}</div>`,2)];
  }
  return `<div class="sentence-layout sentence-step-${step}" style="--tier-count:${rows.length}">${rows.map((row,i)=>row+(i<rows.length-1?connector(i,step===2?6:step===3?(i<2?2:1):step===0||step===1||step===4?2:1):'')).join('')}</div>`;
}
function signedBar(value,max,color,a=.2,b=.75){if(value<0)color="var(--signal-negative)";const amount=Math.abs(value)/Math.max(.0001,max)*50;return `<div class="signed-quantity"><span class="zero-axis"></span><span class="quantity-fill ${value<0?'to-left':'to-right'}" style="--bar-color:${color}" data-motion="fill" data-value="${amount}" data-a="${a}" data-b="${b}"></span></div>`;}
function mechanismResearchScene(step){
  const t=trace(),ei=evidenceIndex(),ri=t.relations.indexOf(prop().relation);
  if(step===7){
    const i=state.selected,d=state.dimension||0,g=t.gates[i],local=t.vectors.local[i][d],global=t.vectors.global[i][d],final=t.vectors.final[i][d],max=Math.max(Math.abs(local),Math.abs(global),Math.abs(final),.01);
    return `<div class="mechanism-layout gate-layout"><section><div class="quant-heading"><h3>Gate</h3><span class="mono">λ = ${fmt(g)}</span></div><div class="gate-ratio"><span style="width:${g*100}%"></span><span style="width:${(1-g)*100}%"></span></div><div class="gate-labels"><span>Riêng <b class="mono">${fmt(g)}</b></span><span>Chung <b class="mono">${fmt(1-g)}</b></span></div></section><section class="gate-quantities">${[['Riêng',local,'var(--text)'],['Chung',global,'var(--signal-positive)'],['Kết hợp',final,'var(--signal-positive)']].map(([label,value,color],j)=>`<div class="quantity-row"><span>${label}</span>${signedBar(value,max,color,.12+j*.18,.38+j*.18)}<span class="mono">${fmt(value)}</span></div>`).join('')}</section><div class="gate-equation mono">${fmt(local)} × ${fmt(g)} + (${fmt(global)}) × ${fmt(1-g)} = <strong>${fmt(final)}</strong></div><section><span class="tier-label">Chọn chiều vector</span>${vectorHTML(t.vectors.final[i],{interactive:true})}</section></div>`;
  }
  if(step===8){
    const positive=t.positive_logits[ei][ri],negative=t.negative_logits[ei][ri],max=Math.max(Math.abs(positive),Math.abs(negative),.01);
    return `<div class="mechanism-layout score-layout"><div class="shared-classifier"><h3>Classifier chung</h3><span class="mono">s = wᵀv + b</span></div><div class="symmetric-scores">${[true,false].map(sign=>{const idx=counterpart(sign),value=sign?positive:negative,color=sign?'var(--signal-positive)':'var(--signal-negative)';return `<section class="${sign?'positive-branch':'negative-branch'}"><h3>${sign?'+ Khẳng định':'− Phủ định'}</h3>${vectorHTML(t.vectors.final[idx],{color})}${revealHTML(`<div class="classifier-line mono">wᵀv + b</div><div class="large-score mono">${fmt(value)}</div>`,sign?.25:.38,sign?.52:.65)}${signedBar(value,max,color,.4,.85)}</section>`;}).join('')}</div></div>`;
  }
  const e=t.evidence[ei],prediction=t.predictions[ei],order=t.scores[ei].map((score,i)=>({score,i})).sort((a,b)=>b.score-a.score),max=Math.max(.01,...order.map(o=>Math.abs(o.score)));
  return `<div class="mechanism-layout result-layout"><div class="result-relation">${entityName(e.head,'head')}<span class="result-predicate">${esc(nice(prediction.relation))}</span>${entityName(e.tail,'tail')}</div><div class="result-comparison"><table><thead><tr><th>Quan hệ</th><th class="positive">+ Khẳng định</th><th class="negative">− Phủ định</th><th>Hiệu điểm</th><th></th></tr></thead><tbody>${order.map(({score,i},rank)=>`<tr class="${rank===0?'winning-row':''}" data-node="${ei*t.relations.length+i}" tabindex="0" role="button" aria-label="Xem ${esc(t.relations[i])}"><td title="${esc(t.relations[i])}">${esc(nice(t.relations[i]))}</td><td class="mono positive">${fmt(t.positive_logits[ei][i])}</td><td class="mono negative">${fmt(t.negative_logits[ei][i])}</td><td class="mono">${fmt(score)}</td><td>${signedBar(score,max,rank===0?'var(--signal-positive)':'var(--muted)',.25+Math.min(rank,10)*.02,.6+Math.min(rank,10)*.02)}</td></tr>`).join('')}</tbody></table></div><div class="result-rule mono">argmaxᵣ [s⁺(r) − s⁻(r)]</div></div>`;
}
function researchControls(){
  if(!state.bundle)return;
  const p=prop();$('controlTokens').innerHTML=`${researchTokens().length} <span>tokens</span>`;
  document.querySelectorAll('#controlSigns [data-control-sign]').forEach(button=>{const active=(button.dataset.controlSign==='+')===p.positive;button.classList.toggle('selected',active);button.setAttribute('aria-pressed',String(active));});
}
function appendixEquation(step,label){
  const mi=s=>`<mi>${s}</mi>`,mo=s=>`<mo>${s}</mo>`,sub=(a,b)=>`<msub>${a}${b}</msub>`,sup=(a,b)=>`<msup>${a}${b}</msup>`,v=mi('v'),i=mi('i'),j=mi('j'),lambda=sub(mi('λ'),i),global=sub(sup(v,mi('global')),i),final=sub(sup(v,mi('final')),i);
  const equations=[
    `${mi('x')}${mo('=')}${mo('(')}${mi('s')}${mo(',')}${mi('h')}${mo(',')}${mi('t')}${mo(')')}`,
    `${sup(mi('p'),mo('±'))}${mo('=')}<mtext>schema</mtext>${mo('⊕')}<mtext>[SEP]</mtext>${mo('⊕')}${mi('s')}`,
    `${mi('H')}${mo('=')}<mtext>BERT</mtext>${mo('(')}${mi('x')}${mo(')')}`,
    `<mtext>EntityRep</mtext>${mo('(')}${mi('a')}${mo(',')}${mi('b')}${mo(')')}${mo('=')}<mtext>LN</mtext>${mo('(')}<mfrac><mrow>${mi('a')}${mo('+')}${mi('b')}</mrow><mn>2</mn></mfrac>${mo('+')}<mtext>Dropout(GELU(</mtext>${mi('W')}${mo('[')}${mi('a')}${mo(';')}${mi('b')}${mo(';')}${mi('a')}${mo('⊙')}${mi('b')}${mo(';')}${mi('a')}${mo('−')}${mi('b')}${mo(']')}<mtext>)))</mtext>`,
    `<mtable rowspacing="1ex"><mtr><mtd>${mi('m')}${mo('=')}${mi('σ')}<mtext>(FFN₁(x))</mtext>${mo('⊙')}<mtext>FFN₂(x)</mtext></mtd></mtr><mtr><mtd><mtext>Sign(x) = LN(m + Dropout(FFN₃(m)))</mtext></mtd></mtr></mtable>`,
    `${sub(mi('W'),mi('ij'))}${mo('=')}${mi('σ')}${mo('(')}${sup(sub(mi('q'),i),mi('T'))}${sub(mi('k'),j)}${mo(')')}${mo(',')}${mi('i')}${mo('≠')}${mi('j')}${mo(';')}${sub(mi('W'),mi('ii'))}${mo('=')}<mn>0</mn>`,
    `${global}${mo('=')}<munder><mo>∑</mo>${j}</munder>${sub(mi('W'),mi('ij'))}${sub(v,j)}`,
    `${final}${mo('=')}${lambda}${sub(v,i)}${mo('+')}${mo('(')}<mn>1</mn>${mo('−')}${lambda}${mo(')')}${global}`,
    `${sup(mi('s'),mo('±'))}${mo('=')}${sup(mi('w'),mi('T'))}${sup(v,mi('final,±'))}${mo('+')}${mi('b')}`,
    `<mover>${mi('r')}<mo>^</mo></mover>${mo('=')}<munder><mo>argmax</mo>${mi('r')}</munder>${mo('(')}${sub(sup(mi('s'),mo('+')),mi('r'))}${mo('−')}${sub(sup(mi('s'),mo('−')),mi('r'))}${mo(')')}`
  ];
  return `<math xmlns="http://www.w3.org/1998/Math/MathML" display="block" aria-label="${esc(label)}"><mrow>${equations[step]}</mrow></math>`;
}
