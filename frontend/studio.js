/* Offline SVG animation + Streamlit's bidirectional component protocol. */
"use strict";
const $ = id => document.getElementById(id);
// Keep playback controls beside the animation, including on narrow screens.
document.querySelector(".stage-panel").appendChild(document.querySelector(".player"));
$("stage").setAttribute("role","group");
$("settingsBtn").setAttribute("aria-label","Thiết lập");
const replayButton=document.createElement('button');replayButton.id='replaySceneBtn';replayButton.className='scene-replay';replayButton.title='Phát lại chuyển động bước này';replayButton.setAttribute('aria-label','Phát lại bước này');replayButton.innerHTML='<svg viewBox="0 0 24 24"><path d="M4 9V3m0 6h6M4 9a8 8 0 1 1-1 7"/></svg><span>Xem lại bước</span>';document.querySelector('.scene-caption').appendChild(replayButton);
const NS = "http://www.w3.org/2000/svg";
const COLOR = {accent:"var(--accent)",negative:"var(--negative)",local:"var(--vector-muted)",text:"var(--text)",muted:"var(--muted)",line:"var(--wire)",surface:"var(--surface)",soft:"var(--soft)",head:"var(--head)",tail:"var(--tail)"};
initializeTheme();
$('app').classList.add('input-collapsed');$('collapseInputBtn').setAttribute('aria-expanded','false');$('collapseInputBtn').textContent='+';
const STEPS = [
  {name:"Thực thể",title:"Chọn hai thực thể",hint:"H: thực thể đầu · T: thực thể đích"},
  {name:"Giả thuyết ±",title:"Ghép quan hệ và loại thực thể",hint:"Mỗi quan hệ tạo hai nhánh + / −"},
  {name:"BERT",title:"Mã hóa câu và schema",hint:"Tách mảnh từ → dãy số"},
  {name:"Đặc trưng",title:"Lấy đặc trưng thực thể và quan hệ",hint:"Bấm H / T / Schema để xem từng nhánh"},
  {name:"Vector mệnh đề",title:"Lọc và ghép các đặc trưng",hint:"Sign (+) · Sign (−) → vector mệnh đề"},
  {name:"Liên kết",title:"Tính liên kết giữa các mệnh đề",hint:"Một liên kết / Cả mạng · Kéo nút trong mạng"},
  {name:"Bằng chứng",title:"Cộng thông tin từ các nguồn",hint:"Bấm một ô số để theo dõi phép nhân và cộng"},
  {name:"Gate",title:"Trộn thông tin riêng và chung",hint:"Bấm một ô số để xem hai phần được trộn"},
  {name:"Chấm điểm",title:"Chấm điểm hai nhánh",hint:"Cùng một classifier cho + và −"},
  {name:"Kết quả",title:"Chọn quan hệ có hiệu điểm lớn nhất",hint:"Điểm (+) − điểm (−) → argmax"}
];
const STEP_SECONDS=6, DURATION=STEPS.length*STEP_SECONDS;
const FRIENDLY = {"mouth of the watercourse":"Đổ vào", "located in or next to body of water":"Nằm cạnh", developer:"Phát triển",publisher:"Phát hành",manufacturer:"Sản xuất"};
const state = {bundle:null,config:null,cases:[],schemas:[],selected:0,mode:"global",time:0,playing:false,speed:1,step:-1,matrix:false,pending:null,ack:null,positions:{},drag:null,edges:[],evidencePage:0,dimension:0,featureFocus:'head',linkView:'network',sourceRank:0,stopAt:null,started:false,reduced:matchMedia("(prefers-reduced-motion: reduce)").matches};
const esc = value => String(value??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const text = (x,y,value,size=16,color=COLOR.text,anchor="start",extra="") => `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" text-anchor="${anchor}" ${!extra.includes("class=")&&/^(?:[−-]?\d|p\d|E\d|×|\[|W[ᵢij])/.test(String(value))?'class="svg-mono"':''} ${extra}>${esc(value)}</text>`;
const measureContext=document.createElement('canvas').getContext('2d');
function textWidth(value,size=16,font='Inter'){measureContext.font=`${size}px "${font}"`;return measureContext.measureText(String(value)).width;}
function fitSize(value,width,size=18,font='Inter'){return Math.min(size,size*width/Math.max(1,textWidth(value,size,font)));}
const stageHeading=document.createElement('div');stageHeading.className='stage-heading';
const panel=document.querySelector('.stage-panel');panel.prepend(stageHeading);stageHeading.append(document.querySelector('.scene-caption'),document.querySelector('.stage-top'));
const short = (value,n=29) => String(value).length>n ? String(value).slice(0,n-1)+"…" : String(value);
const nice = relation => FRIENDLY[relation] || short(relation,32);
const fmt = v => Number(v).toFixed(3);
const clone = value => JSON.parse(JSON.stringify(value));
const trace = () => state.bundle[state.mode === "global" ? "global" : "baseline"];
const prop = () => trace().propositions[state.selected];
const evidenceIndex = () => trace().evidence.findIndex(e=>e.id===prop().evidence_id);
function hypothesis(index=state.selected,html=false){
  const t=trace(),p=t.propositions[index],e=t.evidence.find(e=>e.id===p.evidence_id);
  const verbs={"mouth of the watercourse":["đổ vào","không đổ vào"],"located in or next to body of water":["nằm trong hoặc cạnh","không nằm trong hoặc cạnh"],developer:["được phát triển bởi","không được phát triển bởi"],publisher:["được phát hành bởi","không được phát hành bởi"],manufacturer:["được sản xuất bởi","không được sản xuất bởi"]};
  const verb=verbs[p.relation]?.[p.positive?0:1] || `${p.positive?"có":"không có"} quan hệ “${p.relation}” với`;
  return html?`<strong>${esc(e.head)}</strong> ${esc(verb)} <strong>${esc(e.tail)}</strong>.`:`${e.head} ${verb} ${e.tail}.`;
}
function tell(type,more={}) { parent.postMessage({isStreamlitMessage:true,type,...more},"*"); }
let lastHeight = 0;
function resize(){
  let height;
  try{height=document.fullscreenElement?innerHeight:Math.floor(parent.innerHeight-Math.max(0,window.frameElement?.getBoundingClientRect().top||0)-1);}
  catch{height=innerHeight;}
  height=Math.max(320,height);
  document.documentElement.style.setProperty("--app-height",`${height}px`);
  if(Math.abs(height-lastHeight)>1){lastHeight=height;tell("streamlit:setFrameHeight",{height});}
  if(state.bundle){layoutResearchConnections();Motion.bind();Motion.update();}
}
addEventListener("resize",resize);
try{parent.addEventListener("resize",resize);}catch{}
function notify(message,error=false){$("toast").textContent=message;$("toast").className="toast"+(error?" error":"");$("toast").hidden=false;clearTimeout(notify.timer);notify.timer=setTimeout(()=>{$("toast").hidden=true;},error?10000:3500);}

function requestRun(next){
  if(state.pending)return;
  state.pending=`${Date.now()}-${Math.random().toString(36).slice(2)}`;
  state.playing=false;state.config=next;$("app").classList.add("busy");renderCards();renderPlayer();
  tell("streamlit:setComponentValue",{dataType:"json",value:{id:state.pending,action:"run",config:next}});
  notify("Đang cập nhật mạng suy luận…");
}
function receive(args){
  if(!args.bundle)return;
  const changed=state.ack!==args.ack;
  const oldSelected=state.bundle?prop().id:null;
  state.bundle=args.bundle;state.cases=args.cases;state.schemas=args.available_schemas;
  if(changed||!state.config){
    state.config=clone(args.config);state.ack=args.ack;state.pending=null;$("app").classList.remove("busy");
    state.selected=Math.max(0,trace().propositions.findIndex(p=>p.id===oldSelected));
    state.positions={};
    if(args.error){notify(args.error,true);}else{$("toast").hidden=true;}
  }
  $("sourceBadge").textContent=state.bundle.global.backend==="checkpoint"?"Checkpoint G-NSR":"Mô phỏng";
  $("sourceBadge").className="source-badge"+(state.bundle.global.backend==="checkpoint"?" checkpoint":"");
  $("sourceBadge").title=state.bundle.global.backend==="checkpoint"?"Trọng số checkpoint G-NSR đã được nạp":"Encoder từ khóa minh họa; chưa nạp trọng số huấn luyện.";
  $("caseSelect").innerHTML=state.cases.map((c,i)=>`<option value="${i}" ${c.name===state.config.case_name?"selected":""}>${esc(c.name)}</option>`).join("");
  if(!state.started){state.started=true;state.stopAt=STEP_SECONDS-.001;state.playing=!state.reduced;}
  renderCards();renderScene();renderInspector();renderPlayer();resize();
}
window.addEventListener("message",event=>{if(event.source===parent&&event.data?.type==="streamlit:render")receive(event.data.args);});

function finishScene(){state.playing=false;state.stopAt=null;state.time=(Math.max(0,state.step)+1)*STEP_SECONDS-.001;}
function selectProp(index){const previous=state.step===5&&state.linkView!=="pair"&&!state.matrix?positionNodes(visibleNodes()):null;finishScene();state.selected=index;state.sourceRank=0;const cardIndex=state.config.cards.findIndex(c=>c.id===prop().evidence_id);state.evidencePage=Math.floor(Math.max(0,cardIndex)/cardsPerPage());renderInspector();renderScene(false);renderCards();if(previous&&!state.reduced){$("sceneContent").querySelectorAll('[data-node]').forEach(el=>{const prior=previous[+el.dataset.node];if(prior)el.animate([{transform:`translate(${prior.x-Number(el.dataset.x)}px,${prior.y-Number(el.dataset.y)}px)`},{transform:'translate(0,0)'}],{duration:480,easing:'cubic-bezier(.2,.8,.2,1)'});});$("sceneContent").querySelector('.scene-wires').animate([{opacity:0},{opacity:0,offset:.45},{opacity:1}],{duration:480});}}
function selectEvidence(id){const index=trace().propositions.findIndex(p=>p.evidence_id===id&&p.positive);if(index>=0)selectProp(index);}
function setMode(mode){finishScene();state.mode=mode;renderScene(false);renderInspector();renderCards();}
function setTime(t,pause=true){state.time=Math.max(0,Math.min(DURATION-.001,t));if(pause){state.playing=false;state.stopAt=null;}const step=Math.min(STEPS.length-1,Math.floor(state.time/STEP_SECONDS));if(step!==state.step){state.step=step;renderScene();renderInspector();}Motion.update();renderPlayer();}
function goStep(step){setTime(step*STEP_SECONDS+(state.reduced?STEP_SECONDS-.001:0));state.stopAt=(step+1)*STEP_SECONDS-.001;state.playing=!state.reduced;renderPlayer();}
function play(){if(state.playing){state.playing=false;}else{if(state.time>=DURATION-.1)setTime(0);else if(state.time%STEP_SECONDS>STEP_SECONDS-.03)setTime(state.step*STEP_SECONDS);state.stopAt=null;state.playing=true;}renderPlayer();}
let navStep=-2;
function renderPlayer(){
  $("app").classList.toggle("paused",!state.playing);
  $("playBtn").textContent=state.playing?"Ⅱ":"▶";$("playBtn").setAttribute("aria-label",state.playing?"Tạm dừng animation":"Phát animation");
  $("timeline").value=Math.round(state.time/DURATION*1000);$("timeline").style.background="var(--wire-quiet)";document.querySelector(".timeline-area").style.setProperty("--progress",`${state.time/DURATION*100}%`);
  const stamp=s=>`${String(Math.floor(s/60)).padStart(2,'0')}:${String(Math.floor(s%60)).padStart(2,'0')}`;
  $("timeLabel").textContent=`${stamp(state.time)} / ${stamp(DURATION)}`;
  $("speedBtn").textContent=`${state.speed}×`;
  replayButton.classList.toggle('running',state.playing&&state.stopAt!==null);
  if(navStep!==state.step){navStep=state.step;$("stepNav").innerHTML=STEPS.map((s,i)=>`<button data-step="${i}" class="${i===state.step?"current":i<state.step?"passed":""}" aria-pressed="${i===state.step}" title="${esc(s.title)}"><span class="step-number">${String(i+1).padStart(2,'0')}</span><span>${s.name}</span></button>`).join("");}
}
function bars(values,x,y,width=170,height=46,color=COLOR.accent,animate=false){
  const max=Math.max(.01,...values.map(Math.abs)),w=width/values.length;
  return values.map((v,i)=>{const h=5+Math.abs(v)/max*(height-5);return `<rect x="${x+i*w}" y="${y+(height-h)/2}" width="${Math.max(1,w-2)}" height="${h}" rx="0" fill="${v>=0?color:COLOR.local}" opacity=".85" ${animate?`data-motion="bar" data-y="${y+height/2}" data-a="${.48+i/values.length*.25}" data-b="${.65+i/values.length*.25}"`:""}/>`;}).join("");
}
function renderInspector(){renderPipelineInspector();researchControls();}
function markedHTML(value){return esc(value).replace(/\[H\](.*?)\[\/H\]/gs,"<mark>$1</mark>").replace(/\[T\](.*?)\[\/T\]/gs,'<mark class="tail">$1</mark>');}
function cardsPerPage(){return innerWidth>=1000?4:3;}
function renderCards(){
  const selected=state.bundle?prop().evidence_id:null;
  const size=cardsPerPage(),pages=Math.ceil(state.config.cards.length/size);
  state.evidencePage=Math.min(state.evidencePage,pages-1);
  const visible=state.config.cards.slice(state.evidencePage*size,(state.evidencePage+1)*size);
  $("evidenceCards").style.gridTemplateColumns=`repeat(${visible.length},minmax(0,1fr))`;
  $("cardsPage").textContent=pages>1?`${state.evidencePage+1} / ${pages}`:'';
  $("cardsPrevBtn").hidden=$("cardsNextBtn").hidden=pages<=1;
  $("cardsPrevBtn").disabled=state.evidencePage===0;$("cardsNextBtn").disabled=state.evidencePage>=pages-1;
  $("evidenceCards").innerHTML=visible.map(c=>`<article class="evidence-card ${c.active?"":"inactive"} ${c.id===selected?"selected":""} ${c.active&&(state.mode==="global"||c.id===selected)?"in-scope":""}" data-card="${esc(c.id)}"><div class="card-top"><div class="card-id"><button class="card-select" data-select="${esc(c.id)}">${esc(c.id)}</button></div><button class="toggle" data-toggle="${esc(c.id)}" aria-label="Dùng ${esc(c.id)}" aria-pressed="${c.active}" ${state.pending?"disabled":""}></button></div><div class="card-sentence" data-select="${esc(c.id)}" title="${esc(c.marked.replace(/\[\/?[HT]\]/g,''))}">${markedHTML(c.marked)}</div><button class="edit-card" data-edit="${esc(c.id)}" aria-label="Sửa ${esc(c.id)}">Sửa</button></article>`).join("");
  $("evidenceCards").querySelectorAll("[data-toggle]").forEach(b=>b.onclick=()=>{const next=clone(state.config),card=next.cards.find(c=>c.id===b.dataset.toggle);if(card.active&&next.cards.filter(c=>c.active).length===1){notify("Giữ ít nhất một câu trong hồ sơ.",true);return;}card.active=!card.active;requestRun(next);});
  $("evidenceCards").querySelectorAll("[data-select]").forEach(b=>b.onclick=()=>selectEvidence(b.dataset.select));
  $("evidenceCards").querySelectorAll("[data-edit]").forEach(b=>b.onclick=()=>openEdit(b.dataset.edit));
  $("addBtn").disabled=state.config.cards.length>=8||!!state.pending;
}
function node(index,x,y,r=21,delay=0){
  const p=trace().propositions[index],color=p.positive?COLOR.accent:COLOR.negative,selected=index===state.selected;
  const label=selected?`p${index+1}`:`p${index+1} · ${p.evidence_id}`;
  let labelX=x,labelY=y+r+25,anchor='middle';
  if(selected){labelY=y+18;}
  else if(x<320){labelX=Math.max(90,x-r-12);labelY=y+5;anchor='end';}
  else if(!selected&&x>680){labelX=Math.min(910,x+r+12);labelY=y+5;anchor='start';}
  else if(!selected&&y<248&&y>=85){labelY=y-r-13;}
  return `<g class="svg-node" data-node="${index}" data-x="${x}" data-y="${y}" role="button" tabindex="0" aria-label="Chọn p${index+1} ${esc(hypothesis(index))}"><title>${esc(hypothesis(index))}</title>${selected?`<circle cx="${x}" cy="${y}" r="${r+9}" stroke="${color}" stroke-width="1" fill="none"/>`:''}<circle class="node-disc" cx="${x}" cy="${y}" r="${r}" fill="${color}" stroke="${color}" stroke-width="1.5"/>${text(x,y+(selected?-2:7),p.positive?'+':'−',27,'var(--bg)','middle','class="node-sign"')}${text(labelX,labelY,label,selected?10:14,selected?'var(--bg)':COLOR.muted,anchor,selected?'class="node-sign"':'')}</g>`;
}
function visibleNodes(){
  const t=trace(),size=t.propositions.length;
  if(size<=24)return [...Array(size).keys()];
  const nearest=t.weights[state.selected].map((w,i)=>({w,i})).sort((a,b)=>b.w-a.w).slice(0,23).map(o=>o.i);
  return [...new Set([state.selected,...nearest])];
}
function positionNodes(indices){
  const positions={};
  indices.forEach((j,i)=>{const key=trace().propositions[j].id;
    if(state.positions[key])positions[j]=state.positions[key];
    else if(j===state.selected)positions[j]={x:500,y:248};
    else{const others=indices.filter(j=>j!==state.selected),ii=others.indexOf(j),angle=2*Math.PI*ii/others.length-Math.PI/2;positions[j]={x:500+355*Math.cos(angle),y:246+172*Math.sin(angle)};}
  });return positions;
}
function edgePath(a,b){const dx=b.x-a.x,dy=b.y-a.y,len=Math.max(1,Math.hypot(dx,dy)),pad=28;return {x0:a.x+dx/len*pad,y0:a.y+dy/len*pad,x1:b.x-dx/len*45,y1:b.y-dy/len*45};}
function graphScene(){
  if(state.matrix)return matrixScene();
  const t=trace(),indices=visibleNodes(),pos=positionNodes(indices);let out="";state.edges=[];
  const focus=t.weights[state.selected].map((w,j)=>({w,j})).filter(o=>o.j!==state.selected&&o.w>0&&indices.includes(o.j)).sort((a,b)=>b.w-a.w).slice(0,7);
  indices.forEach(i=>{t.weights[i].map((w,j)=>({w,j})).filter(o=>o.w>0&&o.j!==i&&indices.includes(o.j)).sort((a,b)=>b.w-a.w).slice(0,1).forEach(({w,j})=>{if(i===state.selected)return;const a=pos[j],b=pos[i];out+=`<path d="M${a.x} ${a.y} Q${(a.x+b.x)/2+22} ${(a.y+b.y)/2-18} ${b.x} ${b.y}" fill="none" stroke="#cbd3dc" stroke-width="1" opacity=".65"/>`;});});
  focus.forEach(({w,j})=>{const p=edgePath(pos[j],pos[state.selected]),color=t.propositions[j].positive?COLOR.accent:COLOR.negative;// Curved timeline actors carry the messages; no straight overlay particles.
    const vx=p.x1-p.x0,vy=p.y1-p.y0,bend=(j%2?1:-1)*24,l=Math.max(1,Math.hypot(vx,vy));
    const c1x=p.x0+vx*.33-vy/l*bend,c1y=p.y0+vy*.33+vx/l*bend,c2x=p.x0+vx*.72-vy/l*bend,c2y=p.y0+vy*.72+vx/l*bend;
    const curve=`M${p.x0} ${p.y0}C${c1x} ${c1y} ${c2x} ${c2y} ${p.x1} ${p.y1}`;
    const dx=p.x1-c2x,dy=p.y1-c2y,len=Math.max(1,Math.hypot(dx,dy)),tipx=p.x1-11*dx/len,tipy=p.y1-11*dy/len;
    const rank=focus.findIndex(item=>item.j===j),start=.38+rank*.035;
    out+=Motion.draw(curve,start,start+.17,color,1+w*3)+Motion.reveal(`<path d="M${tipx+4*dy/len} ${tipy-4*dx/len}L${p.x1} ${p.y1}L${tipx-4*dy/len} ${tipy+4*dx/len}" stroke="${color}" fill="none" stroke-width="1.5"><title>Trọng số nguồn p${j+1}: ${fmt(w)}</title></path>`,start+.15,start+.21,0)+Motion.follow(packet(`p${j+1}`,color,48),curve,start+.13,Math.min(.97,start+.38));
  });
  indices.forEach((j,i)=>{const ei=t.evidence.findIndex(e=>e.id===t.propositions[j].evidence_id),origin=t.evidence.length===1?500:150+ei*700/(t.evidence.length-1);out+=Motion.scatter(node(j,pos[j].x,pos[j].y,j===state.selected?30:22),pos[j].x,pos[j].y,j===state.selected?500:origin,j===state.selected?248:450,.02+i*.009,.25+i*.009);});
  out+=text(500,480,`${indices.length} nút hiển thị · Mũi tên đậm hơn có trọng số lớn hơn`,14,COLOR.muted,"middle");
  return out;
}
function matrixScene(){
  const t=trace(),indices=visibleNodes(),n=indices.length,cell=Math.min(30,350/n),size=n*cell,x=(1000-size)/2,y=55;let out="";
  out+=text(500,25,"Mỗi ô: trọng số từ cột nguồn j vào hàng đích i",14,COLOR.muted,"middle");
  indices.forEach((i,row)=>{out+=text(x-12,y+row*cell+cell*.7,`p${i+1}`,Math.min(12,cell*.7),i===state.selected?COLOR.accent:COLOR.muted,"end");indices.forEach((j,col)=>{const w=t.weights[i][j];out+=`<rect class="matrix-cell" data-target="${i}" data-source="${j}" x="${x+col*cell}" y="${y+row*cell}" width="${cell-2}" height="${cell-2}" rx="2" fill="${COLOR.accent}" fill-opacity="${.025+.92*w}" role="button" tabindex="0" aria-label="p${j+1} vào p${i+1}, trọng số ${fmt(w)}"><title>p${j+1} → p${i+1}: ${fmt(w)}</title></rect>`;});});
  out+=text(500,465,"Hàng không chuẩn hóa · Đường chéo bằng 0",13,COLOR.muted,"middle");return out;
}
function renderScene(animate=true){
  if(!state.bundle)return;state.step=Math.min(STEPS.length-1,Math.floor(state.time/STEP_SECONDS));const info=STEPS[state.step];
  $("sceneKicker").textContent=`${state.step+1} / ${STEPS.length}`;$("sceneTitle").textContent=info.title;$("sceneSubtitle").textContent="";$("interactionHint").textContent=info.hint;
  document.querySelector('.legend').hidden=![1,4,5,6,8].includes(state.step);
  $("stageMeta").textContent=`${trace().evidence.length} câu · ${trace().propositions.length} giả thuyết`;
  const currentEvidence=trace().evidence[evidenceIndex()];
  $("currentContext").innerHTML=`<span class="context-id">Đang xét ${esc(currentEvidence.id)}</span>${markedHTML(currentEvidence.marked)}`;
  $("localBtn").classList.toggle("active",state.mode==="local");$("globalBtn").classList.toggle("active",state.mode==="global");
  $("localBtn").setAttribute("aria-pressed",state.mode==="local");$("globalBtn").setAttribute("aria-pressed",state.mode==="global");
  $("matrixBtn").style.color=state.matrix&&state.step===5?COLOR.accent:"";state.edges=[];
  const scenes=[null,null,null,null,null,implicationScene,aggregationScene,null,null,null];
  $("app").dataset.scene=String(state.step);
  const htmlScene=state.step<5||state.step>=7;
  let layout=$('researchScene');if(!layout){layout=document.createElement('div');layout.id='researchScene';document.querySelector('.canvas-wrap').prepend(layout);}
  layout.hidden=!htmlScene;$('stage').style.display=htmlScene?'none':'block';
  if(htmlScene){layout.innerHTML=state.step<5?sentenceResearchScene(state.step):mechanismResearchScene(state.step);$('sceneContent').innerHTML='';}
  else{layout.innerHTML='';$('sceneContent').innerHTML=semanticSVG(scenes[state.step]());separateSceneLayers($('sceneContent'));}
  $("sceneContent").querySelectorAll(".node-appear").forEach(el=>el.classList.remove("node-appear"));
  layoutResearchConnections();Motion.bind();Motion.update();bindNodes();renderPlayer();resize();
}
function bindNodes(){
  const activate=(el,action)=>{el.onclick=action;el.onkeydown=ev=>{if(ev.key==='Enter'||ev.key===' '){ev.preventDefault();ev.stopPropagation();action();}};};
  document.querySelector('.canvas-wrap').querySelectorAll('[data-dimension]').forEach(el=>activate(el,()=>{finishScene();state[el.dataset.dimensionKey||'dimension']=Number(el.dataset.dimension);renderScene(false);renderInspector();}));
  document.querySelector('.canvas-wrap').querySelectorAll('[data-view-key]').forEach(el=>activate(el,()=>{finishScene();state[el.dataset.viewKey]=el.dataset.viewValue;renderScene(false);renderInspector();}));
  document.querySelector(".canvas-wrap").querySelectorAll("[data-token]").forEach(el=>{el.onclick=()=>{state.tokenIndex=Number(el.dataset.token);renderInspector();};el.onkeydown=ev=>{if(ev.key==='Enter'){state.tokenIndex=Number(el.dataset.token);renderInspector();}};});
  document.querySelector(".canvas-wrap").querySelectorAll("[data-node]").forEach(el=>{
    const index=+el.dataset.node;
    if(el.namespaceURI!==NS)el.onclick=()=>selectProp(index);
    el.addEventListener("keydown",ev=>{if(ev.key==="Enter"||ev.key===" "){ev.preventDefault();ev.stopPropagation();selectProp(index);}});
    el.addEventListener("pointerdown",ev=>{
      if(state.step!==5||state.matrix){if(el.namespaceURI===NS)selectProp(index);return;}
      ev.preventDefault();finishScene();state.drag={index,startX:ev.clientX,startY:ev.clientY,moved:false};$("stage").setPointerCapture(ev.pointerId);
    });
  });
  $("sceneContent").querySelectorAll("[data-target]").forEach(el=>{
    const action=()=>{state.selected=+el.dataset.target;notify(`p${+el.dataset.source+1} → p${state.selected+1} · W = ${fmt(trace().weights[state.selected][+el.dataset.source])}`);renderInspector();renderScene(false);};
    el.onclick=action;el.onkeydown=e=>{if(e.key==="Enter"){action();}};
  });
}
$("stage").addEventListener("pointermove",ev=>{if(!state.drag)return;const dx=ev.clientX-state.drag.startX,dy=ev.clientY-state.drag.startY;if(Math.hypot(dx,dy)<4&&!state.drag.moved)return;state.drag.moved=true;const point=$("stage").createSVGPoint();point.x=ev.clientX;point.y=ev.clientY;const p=point.matrixTransform($("stage").getScreenCTM().inverse());state.positions[trace().propositions[state.drag.index].id]={x:Math.max(60,Math.min(940,p.x)),y:Math.max(55,Math.min(420,p.y))};renderScene(false);});
$("stage").addEventListener("pointerup",ev=>{if(!state.drag)return;const {index,moved}=state.drag;state.drag=null;if($("stage").hasPointerCapture(ev.pointerId))$("stage").releasePointerCapture(ev.pointerId);if(!moved)selectProp(index);});
$("stage").addEventListener("pointercancel",()=>{state.drag=null;});

document.querySelectorAll('[data-control-sign]').forEach(button=>button.onclick=()=>selectProp(counterpart(button.dataset.controlSign==='+')));
$('collapseInputBtn').onclick=()=>{const collapsed=$('app').classList.toggle('input-collapsed');$('collapseInputBtn').setAttribute('aria-expanded',String(!collapsed));$('collapseInputBtn').textContent=collapsed?'+':'−';resize();};
let editId=null;
function openEdit(id=null){editId=id;$("editTitle").textContent=id?`Sửa ${id}`:"Thêm bằng chứng";$("editText").value=id?state.config.cards.find(c=>c.id===id).marked:"";$("deleteBtn").hidden=!id;$("editDialog").showModal();}
$("editForm").onsubmit=ev=>{ev.preventDefault();const next=clone(state.config),value=$("editText").value.trim();if(!value)return;
  if(editId)next.cards.find(c=>c.id===editId).marked=value;
  else{const max=Math.max(0,...next.cards.map(c=>Number(c.id.replace(/\D/g,""))||0));next.cards.push({id:`E${max+1}`,marked:value,active:true});}
  $("editDialog").close();requestRun(next);
};
$("deleteBtn").onclick=()=>{const next=clone(state.config);next.cards=next.cards.filter(c=>c.id!==editId);if(!next.cards.some(c=>c.active)){notify("Giữ ít nhất một câu đang bật.",true);return;}$("editDialog").close();requestRun(next);};
let settingsSchemas=[],selectedRelations=new Set();
function renderSchemaOptions(){const filter=$("schemaSearch").value.toLowerCase();$("schemaOptions").innerHTML=settingsSchemas.filter(s=>s.relation.toLowerCase().includes(filter)).map(s=>`<label><input type="checkbox" value="${esc(s.relation)}" ${selectedRelations.has(s.relation)?"checked":""}>${esc(s.relation)}</label>`).join("");$("relationCount").textContent=`(${selectedRelations.size})`;$("schemaOptions").querySelectorAll("input").forEach(el=>el.onchange=()=>{if(el.checked){if(selectedRelations.size>=15){el.checked=false;notify("Tối đa 15 quan hệ.",true);return;}selectedRelations.add(el.value);}else selectedRelations.delete(el.value);$("relationCount").textContent=`(${selectedRelations.size})`;});}
function openSettings(){settingsSchemas=clone(state.schemas);for(const s of state.config.schemas)if(!settingsSchemas.some(x=>x.relation===s.relation))settingsSchemas.push(s);selectedRelations=new Set(state.config.schemas.map(s=>s.relation));$("schemaSearch").value="";$("backendSelect").value=state.config.backend;$("checkpointPath").value=state.config.checkpoint;$("deviceSelect").value=state.config.device;$("checkpointFields").hidden=state.config.backend!=="checkpoint";renderSchemaOptions();$("settingsDialog").showModal();}
$("settingsForm").onsubmit=ev=>{ev.preventDefault();if(selectedRelations.size<2){notify("Chọn ít nhất 2 quan hệ.",true);return;}const next=clone(state.config);next.backend=$("backendSelect").value;next.checkpoint=$("checkpointPath").value.trim();next.device=$("deviceSelect").value;next.schemas=settingsSchemas.filter(s=>selectedRelations.has(s.relation));$("settingsDialog").close();requestRun(next);};
$("schemaSearch").oninput=renderSchemaOptions;$("backendSelect").onchange=()=>{$("checkpointFields").hidden=$("backendSelect").value!=="checkpoint";};
$("schemaUpload").onchange=async ev=>{const file=ev.target.files[0];if(!file)return;if(file.size>1_000_000){notify("Schema quá lớn (tối đa 1 MB).",true);return;}try{const rows=JSON.parse(await file.text());if(!Array.isArray(rows)||rows.length<2||rows.length>100||rows.some(s=>!s||typeof s.relation!=="string"||typeof s.positive_template!=="string"||typeof s.negative_template!=="string"))throw Error("Schema cần danh sách relation, positive_template, negative_template.");settingsSchemas=rows;selectedRelations=new Set(rows.slice(0,15).map(s=>s.relation));renderSchemaOptions();}catch(error){notify(error.message,true);}ev.target.value="";};
function details(){return pipelineDetails();}
$("playBtn").onclick=play;$("resetBtn").onclick=()=>{setTime(0);state.playing=true;renderPlayer();};
replayButton.onclick=()=>goStep(Math.max(0,state.step));

$("timeline").oninput=ev=>setTime(Number(ev.target.value)/1000*DURATION);
$("prevBtn").onclick=()=>goStep(Math.max(0,state.step-1));
$("nextBtn").onclick=()=>goStep(Math.min(STEPS.length-1,state.step+1));
$("cardsPrevBtn").onclick=()=>{state.evidencePage=Math.max(0,state.evidencePage-1);renderCards();};
$("cardsNextBtn").onclick=()=>{state.evidencePage++;renderCards();};
$("fullscreenBtn").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();resize();}catch{notify('Dùng F11 để mở toàn màn hình.');}};
document.addEventListener('fullscreenchange',resize);
$("speedBtn").onclick=()=>{state.speed=state.speed===1?1.5:state.speed===1.5?2:state.speed===2?.5:1;renderPlayer();};
$("stepNav").onclick=ev=>{const b=ev.target.closest("[data-step]");if(b)goStep(Number(b.dataset.step));};
$("localBtn").onclick=()=>setMode("local");$("globalBtn").onclick=()=>setMode("global");
$("matrixBtn").onclick=()=>{state.matrix=!state.matrix;setTime(6*STEP_SECONDS-.001);renderScene();};
$("settingsBtn").onclick=openSettings;$("detailsBtn").onclick=details;$("addBtn").onclick=()=>openEdit();
$("caseSelect").onchange=ev=>{const c=state.cases[+ev.target.value],next=clone(state.config);next.case_name=c.name;next.cards=c.evidence.map((marked,i)=>({id:`E${i+1}`,marked,active:true}));next.schemas=c.relations.map(r=>state.schemas.find(s=>s.relation===r));state.positions={};setTime(0);requestRun(next);};
$("exportBtn").onclick=()=>{const blob=new Blob([JSON.stringify({...state.bundle,config:state.config},null,2)],{type:"application/json"}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="gnsr-trace.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.querySelectorAll(".close-dialog").forEach(b=>b.onclick=()=>b.closest("dialog").close());
document.querySelectorAll("dialog").forEach(d=>d.addEventListener("click",ev=>{if(ev.target===d){const r=d.getBoundingClientRect();if(ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom)d.close();}}));
document.querySelector(".brand").onclick=ev=>{ev.preventDefault();setTime(0);};
window.addEventListener("keydown",ev=>{if(["INPUT","TEXTAREA","SELECT"].includes(document.activeElement?.tagName)||document.querySelector("dialog[open]"))return;if(ev.key===" "&&document.activeElement?.closest("button,[role=button],a"))return;if(ev.key===" "){ev.preventDefault();play();}if(ev.key==="ArrowRight"){ev.preventDefault();goStep(Math.min(STEPS.length-1,state.step+1));}if(ev.key==="ArrowLeft"){ev.preventDefault();goStep(Math.max(0,state.step-1));}});
let last=performance.now(),lastPaint=0;
function tick(now){
  const dt=Math.min(2,(now-last)/1000);last=now;
  if(state.playing&&state.bundle&&!state.pending){const previousStep=state.step;state.time+=dt*state.speed;if(state.stopAt!==null&&state.time>=state.stopAt){state.time=state.stopAt;state.playing=false;}if(state.time>=DURATION){state.time=DURATION-.001;state.playing=false;}const nextStep=Math.min(STEPS.length-1,Math.floor(state.time/STEP_SECONDS));if(nextStep!==previousStep){state.step=nextStep;renderScene();renderInspector();}renderPlayer();}
  if(state.bundle&&now-lastPaint>33){lastPaint=now;
    Motion.update();
    if(!state.reduced&&state.edges.length&&state.playing){$("animatedParticles").innerHTML=state.edges.map((e,i)=>{const f=((state.time*.35+i*.17)%1),x=e.x0+(e.x1-e.x0)*f,y=e.y0+(e.y1-e.y0)*f;return `<circle cx="${x}" cy="${y}" r="${2+e.w*2}" fill="${e.color}"/>`;}).join("");}
    else $("animatedParticles").innerHTML="";
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
tell("streamlit:componentReady",{apiVersion:1});resize();
document.fonts.ready.then(()=>{if(state.bundle)renderScene(false);});
