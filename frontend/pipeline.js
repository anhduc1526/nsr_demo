/* The ten inference stages. All learned values come from the exported trace. */
"use strict";
function svgLines(value,x,y,width=50,maxLines=4,size=18,color=COLOR.text){
  const words=String(value).split(/\s+/),rows=[],pixelWidth=width*size*.49;let line='';
  for(const word of words){const next=(line+' '+word).trim();if(textWidth(next,size)>pixelWidth&&line){rows.push(line);line=word;}else line=next;}
  if(line)rows.push(line);
  return `<g><title>${esc(value)}</title>${rows.slice(0,maxLines).map((row,i)=>{
    let label=row;if(i===maxLines-1&&rows.length>maxLines){while(label&&textWidth(label+'…',size)>pixelWidth)label=label.slice(0,-1);label+='…';}
    return text(x,y+i*(size+7),label,fitSize(label,pixelWidth,size),color);
  }).join('')}</g>`;
}
function box(x,y,w,h,label,fill=COLOR.soft,stroke=COLOR.line){return `<rect class="diagram-block" x="${x}" y="${y}" width="${w}" height="${h}" rx="2" fill="${fill}" stroke="${stroke}"/>`+(label?text(x+16,y+27,label,fitSize(label,w-32,17),COLOR.text):'');}
function arrow(x0,y0,x1,y1,color=COLOR.accent){const dx=x1-x0,dy=y1-y0,l=Math.max(1,Math.hypot(dx,dy)),tx=x1-9*dx/l,ty=y1-9*dy/l;return `<path d="M${x0} ${y0}L${x1} ${y1}" stroke="${color}" fill="none" stroke-width="1.7"/><path d="M${tx+4*dy/l} ${ty-4*dx/l}L${x1} ${y1}L${tx-4*dy/l} ${ty+4*dx/l}" stroke="${color}" fill="none" stroke-width="1.7"/>`;}
function featureVector(name,index=state.selected){
  const t=trace(),exported=t.encoding?.[name]?.[index];if(exported)return exported;
  // Also support traces held by an already-running Streamlit session.
  if(t.backend==='teaching'&&(name==='query'||name==='key'))return [...t.vectors.local[index].slice(1).map(v=>v/Math.sqrt(2)),name==='query'?-1.3:1];
  return t.vectors.local[index];
}
function counterpart(positive=true){const mid=trace().propositions.length/2;return state.selected%mid+(positive?0:mid);}
function addFlow(x0,y0,x1,y1,color=COLOR.accent,w=.8){state.edges.push({x0,y0,x1,y1,color,w});return arrow(x0,y0,x1,y1,color);}

function implicationScene(){
  const linkTabs=[{value:'pair',label:'Một liên kết'},{value:'network',label:'Cả mạng'},{value:'matrix',label:'Ma trận X-Ray'}];
  if(state.matrix||state.linkView==='matrix'){state.matrix=true;state.linkView='matrix';return matrixScene();}
  if(state.linkView!=='pair')return sceneTabs(linkTabs,'linkView',20,5,128,8)+graphScene();
  const t=trace(),source=incomingSources()[state.sourceRank||0],target=state.selected;
  if(!source)return sceneTabs(linkTabs,'linkView',20,61,128,8)+text(500,245,'Không có liên kết đang mở',25,COLOR.muted,'middle')+text(500,287,'Vector bằng chứng chung = 0',19,COLOR.muted,'middle');
  const w=source.w;
  const raw=t.encoding?.implication_logits?.[target]?.[source.i]??(w>0&&w<1?Math.log(w/(1-w)):0);
  const q=t.encoding?.query_sample?.[target]||(t.backend==='teaching'?featureVector('query',target):null),k=t.encoding?.key_sample?.[source.i]||(t.backend==='teaching'?featureVector('key',source.i):null),dimension=state.linkDimension||0,worked=q&&k,product=worked?q[dimension]*k[dimension]:0;
  let out=Motion.phases(['So một cặp mệnh đề','Chiếu → tích vô hướng','Sigmoid → độ liên kết']);
  out+=sceneTabs(linkTabs,'linkView',20,61,128,8);
  for(const [index,y,label,feature] of [[source.i,147,'Nguồn j','key'],[target,308,'Đích i','query']]){
    out+=box(40,y,305,119,'')+text(57,y+29,`${label} · p${index+1}`,18,index===target?COLOR.accent:COLOR.local)+svgLines(hypothesis(index),57,y+58,31,2,16);
    out+=Motion.draw(`M345 ${y+58}H415`,.14,.35,COLOR.local);
    const values=worked?(index===target?q:k):featureVector(feature,index);
    out+=Motion.reveal(text(365,y+21,index===target?'proj₁':'proj₂',16,COLOR.muted)+vectorTiles(values,415,y+40,235,{count:4,interactive:!!worked,dimensionKey:'linkDimension',more:true}),.28,.46);
    if(worked){const x=415+dimension*215/3+33;out+=Motion.draw(`M${x} ${y+63}L${x} ${index===target?302:260}`, .43,.59,COLOR.accent)+Motion.move(packet(Number(values[dimension]).toFixed(2),COLOR.accent,66),x,y+63,533,281,.43,.62);}
    else out+=Motion.draw(`M650 ${y+63}Q705 ${y+63} 713 281`,.45,.61,COLOR.accent)+Motion.move(packet('vector',COLOR.accent),650,y+63,726,281,.43,.64);
  }
  if(worked){const rest=raw-product;out+=Motion.reveal(text(533,286,`${q[dimension].toFixed(2)} × ${k[dimension].toFixed(2)} = ${product.toFixed(2)}`,18,COLOR.text,'middle')+text(742,362,`${rest<0?'−':'+'} ${fmt(Math.abs(rest))} (các ô khác)`,15,COLOR.muted,'middle'),.6,.74)+Motion.draw('M650 281H690',.65,.77,COLOR.accent);}
  out+=Motion.reveal(box(690,229,105,105,'')+text(742,266,worked?'Σ':'Tích',20,COLOR.muted,'middle')+text(742,304,fmt(raw),24,COLOR.text,'middle'),.68,.8);
  out+=Motion.draw('M795 281H840',.7,.82,COLOR.accent);
  out+=Motion.reveal(box(840,225,120,114,'','#eaf0f7',COLOR.accent)+text(900,254,'sigmoid',16,COLOR.accent,'middle')+text(900,294,fmt(w),28,COLOR.accent,'middle')+text(900,322,'Wᵢⱼ',16,COLOR.muted,'middle'),.79,.94);
  out+=text(500,477,`p${source.i+1} → p${target+1}    ·    0 = ngắt liên kết    ·    1 = liên kết mạnh`,17,COLOR.muted,'middle');return out;
}
function incomingSources(){return trace().weights[state.selected].map((w,i)=>({w,i})).filter(s=>s.w>0&&s.i!==state.selected).sort((a,b)=>b.w-a.w);}
function aggregationScene(){
  const t=trace(),sources=incomingSources(),shown=sources.slice(0,3),d=state.dimension||0,total=t.vectors.global[state.selected][d];
  let out=Motion.phases(['Chọn một ô số','Nhân trọng số từng nguồn','Cộng vào cùng một ô']);
  out+=text(40,75,`Vector nguồn · ô ${d+1}`,16,COLOR.muted)+text(385,75,'Trọng số',16,COLOR.muted)+text(536,75,'Phần đóng góp',16,COLOR.muted);
  shown.forEach(({w,i},j)=>{const y=113+j*98,p=t.propositions[i],c=p.positive?COLOR.accent:COLOR.negative,v=t.vectors.local[i][d],a=.19+j*.08;
    out+=text(40,y-10,`${p.evidence_id} · p${i+1} · ${nice(p.relation)}`,15,COLOR.muted)+vectorTiles(t.vectors.local[i],40,y,310,{count:6,interactive:true,color:c});
    out+=text(374,y+30,'×',24,COLOR.muted)+numberTile(w,400,y,83,46,COLOR.local);
    out+=Motion.draw(`M483 ${y+23}H535`,a,a+.16,c);
    out+=Motion.follow(signal(c),`M490 ${y+23}H528`,a,a+.17);
    out+=Motion.reveal(numberTile(v*w,535,y,90,46,c),a+.15,a+.25);
    out+=Motion.draw(`M625 ${y+23} C690 ${y+23} 655 259 708 259`,a+.22,a+.4,c);
    out+=Motion.follow(packet((v*w).toFixed(2),c,64),`M640 ${y+23}C690 ${y+23} 655 259 695 259`,a+.24,a+.45);
  });
  out+=box(708,212,85,94,'')+text(750,252,'Σ',32,COLOR.text,'middle')+text(750,286,'Cộng',15,COLOR.muted,'middle');
  out+=Motion.draw('M793 259H835',.72,.85,COLOR.accent);
  out+=Motion.reveal(text(895,190,`Ô ${d+1} · tổng`,18,COLOR.accent,'middle')+numberTile(total,835,220,120,78,COLOR.accent,true),.82,.97);
  const rest=sources.slice(3).reduce((sum,s)=>sum+s.w*t.vectors.local[s.i][d],0);
  if(sources.length>3){out+=Motion.reveal(text(40,426,`+ ${sources.length-3} nguồn còn lại`,18,COLOR.muted)+numberTile(rest,535,397,90,43,COLOR.local),.57,.71)+Motion.draw('M625 419C693 419 665 259 708 259',.65,.82,COLOR.local)+Motion.follow(packet(rest.toFixed(2),COLOR.local,64),'M640 419C693 419 665 259 695 259',.65,.84);}
  const terms=shown.map(s=>s.w*t.vectors.local[s.i][d]);if(sources.length>3)terms.push(rest);
  out+=Motion.window(Motion.sum(terms,terms.map((_,j)=>j===3?.84:.64+j*.08),750,342),.3,.89);
  const calculation=terms.map((v,j)=>j?`${v<0?'−':'+'} ${fmt(Math.abs(v))}`:fmt(v)).join(' ');
  out+=Motion.reveal(text(500,480,`${calculation||'0'} = ${fmt(total)}`,20,COLOR.text,'middle'),.85,.98);
  return out;
}
function renderPipelineInspector(){
  const t=trace(),p=prop(),s=Math.max(0,state.step),ei=evidenceIndex(),ri=t.relations.indexOf(p.relation),e=t.evidence[ei];
  $('inspectorTitle').textContent=s===9?'Quan hệ':'Đang xét';$('propBadge').textContent=`${e.id} · p${state.selected+1}`;
  let body='',caption='';
  if(s===0){body=`<dl class="pair-list"><dt>H</dt><dd>${esc(e.head)}</dd><dt>T</dt><dd>${esc(e.tail)}</dd></dl>`;caption='Hai đối tượng cần tìm quan hệ.';}
  if(s===1){body=`<div class="small-equation">${t.evidence.length} × ${t.relations.length} × 2 = <b>${t.propositions.length}</b></div>`;caption='Câu × quan hệ × hai nhánh.';}
  if(s===2){const tokens=t.encoding?.tokens?.[state.selected]||p.input_text.match(/\[[^\]]+\]|[\w'-]+|[^\s\w]/g)||[];body=`<div class="inspector-value">${tokens.length}<small> tokens</small></div>`;if(state.tokenIndex!=null&&tokens[state.tokenIndex])body+=`<code class="token-readout">${esc(tokens[state.tokenIndex])}</code>`;caption='Bấm token để chọn. Mỗi dãy số giữ thông tin từ ngữ cảnh.';}
  if(s===3){body=`<div class="feature-readout">${esc(state.featureFocus==='relation'?'Quan hệ':state.featureFocus==='tail'?e.tail:e.head)}</div><div class="operation-stack"><span>Hai vector ở hai vị trí biên</span><span>Ghép → biến đổi → chuẩn hóa</span></div>`;caption='Đổi H / T / Schema để theo dõi từng đầu ra.';}
  if(s===4){body=`<div class="operation-stack"><span>FFN₁ → sigmoid</span><span>× FFN₂ → FFN₃</span><span>Add & Norm → nối vector</span></div>`;caption='Hai nhánh dùng hai bộ Sign riêng.';}
  if(s===5||s===6){const src=incomingSources().slice(0,3);body=`<div class="incoming-list">${src.map((v,rank)=>`<button data-incoming="${v.i}" data-rank="${rank}" class="${s===5&&rank===state.sourceRank?'chosen':''}" title="${esc(hypothesis(v.i))}"><span>p${v.i+1} → p${state.selected+1}<br>${t.propositions[v.i].evidence_id} · ${t.propositions[v.i].positive?'+':'−'} ${esc(nice(t.propositions[v.i].relation))}</span><small>${fmt(v.w)}</small></button>`).join('')}</div>`;caption=s===5?'Bấm nguồn để xem một liên kết cụ thể.':`Đang theo dõi ô ${1+(state.dimension||0)}. Bấm ô khác ngay trên vector.`;}
  if(s===7){const g=t.gates[state.selected];body=`<div class="mix-track"><span style="width:${g*100}%"></span></div><div class="mix-labels"><span>Riêng × ${fmt(g)}</span><span>Chung × ${fmt(1-g)}</span></div>`;caption='Hệ số trộn, không phải xác suất.';}
  if(s===8||s===9){body=`<div class="logit-row"><span class="positive">Điểm (+)</span><b>${fmt(t.positive_logits[ei][ri])}</b></div><div class="logit-row"><span class="negative">Điểm (−)</span><b>${fmt(t.negative_logits[ei][ri])}</b></div>`;if(s===9)body+=`<div class="score-difference">${fmt(t.scores[ei][ri])}</div>`;else if(t.encoding?.classifier_contributions){const contributions=t.encoding.classifier_contributions[state.selected],bias=t.encoding.classifier_bias;body+=`<div class="classifier-sum">Σ đóng góp: ${fmt(contributions.reduce((a,b)=>a+b,0))}<br>Bias: ${fmt(bias)}</div>`;}caption=s===8?'Cùng trọng số w và bias b cho hai nhánh.':'Hiệu điểm lớn nhất thắng.';}
  const diag=typeof diagnoseEvidence==='function'?diagnoseEvidence(t,ei):null;
  let diagHTML='';
  if(diag&&(diag.status==='wrong'||diag.status==='warn')){
    const goldTxt=diag.gold==='__none__'?'∅ Không có quan hệ':nice(diag.gold||'');
    let stepNote=diag.reason;
    if(s===0||s===1)stepNote=`Dự đoán: ${nice(t.predictions[ei].relation)} · Nhãn chuẩn: ${goldTxt}. ${diag.headline}.`;
    else if(s===2)stepNote='BERT mã hóa chung câu và schema: từ khóa phụ trong câu dễ kéo Cross-Attention tại [HEAD]/[TAIL] khỏi động từ cốt lõi.';
    else if(s===3)stepNote='Hạn chế Bước 04: EntityRep chỉ đọc 6 vị trí biên ([H],[T],[HEAD],[/HEAD],[TAIL],[/TAIL]), bỏ qua động từ ở giữa nên dễ nhầm quan hệ đồng kiểu hoặc ngược chiều.';
    else if(s===4)stepNote='Hai nhánh Sign(+) và Sign(−) biến đổi độc lập; khi câu có phủ định hoặc từ khóa nhiễu, hai nhánh dễ đồng âm hoặc đồng dương.';
    else if(s===5||s===6)stepNote='Hạn chế Bước 06–07: Thiếu ràng buộc loại trừ nội câu; ứng viên sai tự tin vẫn phát W ≈ 1 sang toàn mạng (bấm Ma trận X-Ray → Nhãn chuẩn để xem ô vi phạm đỏ).';
    else if(s===7)stepNote=`Hạn chế Bước 08: Gate bottleneck bão hòa λ = ${fmt(t.gates[state.selected])}, nên nhánh toàn cục (1−λ) gần 0 và không thể sửa lỗi cục bộ.`;
    diagHTML=`<div class="inspector-diag ${diag.status}"><strong>${diag.status==='wrong'?'✗ Giải thích lỗi (Hạn chế)':'⚠ Cảnh báo hạn chế'}</strong><p>${esc(stepNote)}</p></div>`;
  }
  $('inspectorBody').innerHTML=(s===0?'':`<p class="hypothesis-statement">${hypothesis(s===9?counterpart(true):state.selected,true)}</p>`)+`<div class="inspector-section">${body}</div><p class="inspector-note">${esc(caption)}</p>${diagHTML}`;
  $('inspectorBody').querySelectorAll('[data-incoming]').forEach(b=>b.onclick=()=>{if(s===5){finishScene();state.sourceRank=Number(b.dataset.rank);state.linkView='pair';state.matrix=false;renderScene(false);renderInspector();}else selectProp(+b.dataset.incoming);});
}
function pipelineDetails(){
  const t=trace(),s=Math.max(0,state.step),g=t.gates[state.selected],meta=t.metadata||{};
  let gateNote=meta.gate_type==='bottleneck'
    ?'Gate học được dạng bottleneck (6144 → 768 → 1) nhận [local; global], cân bằng hai nguồn rồi chuyển tiếp. Đây là xấp xỉ soft disjunction, không phải phần trăm nguyên nhân.'
    :'Gate học được nhận [local; global], cân bằng hai nguồn rồi chuyển tiếp. Đây là xấp xỉ soft disjunction, không phải phần trăm nguyên nhân.';
  if(t.backend==='checkpoint'&&meta.gate_type==='bottleneck'&&g>0.99){
    gateNote+=' Trên checkpoint hiện tại, gate bottleneck trong chế độ Cả hồ sơ thường bão hòa gần λ ≈ 1.0 (ưu tiên mạnh biểu diễn cục bộ).';
  }
  const formula=['sentence + head span + tail span','p = schema⁺ [SEP] sentence; ¬p = schema⁻ [SEP] sentence','BERT(input_ids, attention_mask)','EntityRep = LN((start + end)/2 + Dropout(GELU(W[start; end; start⊙end; start−end])))','Sign(x) = LN(m + Dropout(FFN₃(m))); m = sigmoid(FFN₁(x)) ⊙ FFN₂(x)','W = sigmoid(proj₁(V) · proj₂(V)ᵀ); Wᵢᵢ = 0','vᵢ_global = Σⱼ Wᵢⱼvⱼ',`vᵢ_final = ${fmt(g)}vᵢ + ${fmt(1-g)}vᵢ_global`,'logit = wᵀv_final + b','r̂ = argmaxᵣ(logit⁺ − logit⁻)'];
  const notes=['H và T là hai span được cung cấp, không phải một bước NER tự động.','Schema gồm vị từ quan hệ và loại của H/T. Hai schema dùng trong code nguồn được giữ nguyên.','Đây là đường inference. Với checkpoint, token và đặc trưng hiển thị lấy từ tokenizer/encoder thật; chế độ mô phỏng dùng sơ đồ và đặc trưng minh họa. Không hiển thị attention giả.','Các marker câu tạo đặc trưng head và tail; các placeholder schema đi qua Relation (FFN, residual, LayerNorm).','Cùng một Sign áp dụng cho đặc trưng quan hệ và cặp thực thể trong mỗi nhánh. Sau đó nối hai kết quả thành vector mệnh đề.','Giữ đúng chiều theo code: hàng i nhận nguồn cột j. Không chuẩn hóa tổng hàng; tự nối đường chéo bị loại bỏ.','Hình chỉ vẽ vài nguồn; tổng thực sử dụng toàn bộ mệnh đề trong batch, trừ tự liên kết. Đây là phép xấp xỉ soft Modus Ponens.',gateNote,'Classifier tuyến tính dùng chung cho các mệnh đề. Inference giữ logits, không biến chúng thành phần trăm tin cậy.','Chọn trong tập ứng viên; không có bộ phát hiện no-relation. Zero-shot cần đối chiếu nhãn ứng viên với train_labels.'];
  let metaHTML='';
  if(t.backend==='checkpoint'){
    const zsText=meta.zero_shot_verified===true?'Zero-shot đã xác minh (0 nhãn trùng train)':Array.isArray(meta.seen_candidate_labels)&&meta.seen_candidate_labels.length?`Có nhãn đã học: ${meta.seen_candidate_labels.join(', ')}`:'Chưa có metadata train_labels';
    const gateLabel=meta.gate_type==='bottleneck'?'Bottleneck (4.72M)':'FeedForward (302M)';
    const devF1=typeof meta.dev_f1==='number'?`${(meta.dev_f1*100).toFixed(2)}%`:'—';
    const epochText=meta.epoch!=null?(meta.num_epochs_trained?`${meta.epoch+1} / ${meta.num_epochs_trained}`:String(meta.epoch+1)):'—';
    const runtime=state.bundle?.seconds!=null?`${state.bundle.seconds}s (${String(meta.device||'cpu').toUpperCase()})`:String(meta.device||'cpu').toUpperCase();
    const tcText=meta.use_type_constraints===false?'Đã tắt (...)':'Đang bật (...)';
    metaHTML=`<div class="detail-meta"><div><span>Checkpoint</span><b>${esc(meta.checkpoint_name||'checkpoint')}</b></div><div><span>Backbone</span><b>${esc(meta.encoder_name||'BERT')}</b></div><div><span>Gate</span><b>${esc(gateLabel)}</b></div><div><span>Dev F1 · Epoch</span><b>${esc(devF1)} · Ep ${esc(epochText)}</b></div><div><span>Kiểm tra Zero-shot</span><b>${esc(zsText)}</b></div><div><span>Ràng buộc kiểu · Runtime</span><b>${esc(tcText)} · ${esc(runtime)}</b></div></div>`;
  }
  $('detailBody').innerHTML=`<div class="overline">${esc(STEPS[s].name)}</div><div class="detail-formula">${appendixEquation(s,formula[s])}</div><p class="detail-copy">${esc(notes[s])}</p>${metaHTML}<div class="detail-schema">${esc(prop().input_text)}</div><p class="detail-copy">Nguồn: ${t.backend==='checkpoint'?'checkpoint G-NSR':'encoder từ khóa minh họa, không phải trọng số đã huấn luyện'}. Từng câu = ngắt liên kết giữa câu trên cùng checkpoint.</p><details><summary>Trong lúc huấn luyện</summary><p class="detail-copy">L = ζ₁ L_prediction + ζ₂ L_implication. Prediction loss giám sát hai nhánh; implication loss dùng bảng chân trị kéo theo (đúng → sai nhận 0). Demo này chỉ chạy inference, không cập nhật trọng số.</p></details>`;
  $('detailDialog').showModal();
}
