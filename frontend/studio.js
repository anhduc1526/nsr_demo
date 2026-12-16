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
  {name:"Liên kết",title:"Tính liên kết giữa các mệnh đề",hint:"Một liên kết · Cả mạng · Ma trận X-Ray (Hình 5)"},
  {name:"Bằng chứng",title:"Cộng thông tin từ các nguồn",hint:"Bấm một ô số để theo dõi phép nhân và cộng"},
  {name:"Gate",title:"Trộn thông tin riêng và chung",hint:"Bấm một ô số để xem hai phần được trộn"},
  {name:"Chấm điểm",title:"Chấm điểm hai nhánh",hint:"Cùng một classifier cho + và −"},
  {name:"Kết quả",title:"Chọn quan hệ có hiệu điểm lớn nhất",hint:"Điểm (+) − điểm (−) → argmax"}
];
const STEP_SECONDS=6, DURATION=STEPS.length*STEP_SECONDS;
const FRIENDLY = {
  "mouth of the watercourse":"Đổ vào",
  "located in or next to body of water":"Nằm cạnh vùng nước",
  developer:"Phát triển",
  publisher:"Phát hành",
  manufacturer:"Sản xuất",
  "mountain range":"Dãy núi",
  operator:"Đơn vị vận hành",
  movement:"Trào lưu",
  "participant of":"Tham dự sự kiện",
  "heritage designation":"Danh hiệu di sản",
  author:"Tác giả",
  "stock exchange":"Sàn chứng khoán",
  "director of photography":"Đạo diễn hình ảnh",
  employer:"Nơi làm việc",
  "production company":"Hãng sản xuất",
  "award received":"Giải thưởng",
  "cast member":"Diễn viên",
  "cause of death":"Nguyên nhân mất",
  "member of sports team":"Đội thể thao",
  "parent organization":"Tổ chức mẹ",
  "product or material produced":"Sản phẩm tạo ra",
  producer:"Nhà sản xuất",
  industry:"Ngành nghề",
  "material used":"Chất liệu",
  "present in work":"Xuất hiện trong tác phẩm",
  "ethnic group":"Nhóm dân tộc",
  "parent taxon":"Đơn vị phân loại cha",
  causative_agent_of:"Tác nhân gây bệnh",
  ingredient_of:"Thành phần của",
  is_normal_tissue_origin_of_disease:"Mô gốc của bệnh",
  is_primary_anatomic_site_of_disease:"Vị trí giải phẫu của bệnh",
  gene_found_in_organism:"Gen/protein trong sinh vật",
  gene_plays_role_in_process:"Gen tham gia quá trình",
  biological_process_involves_gene_product:"Quá trình liên quan sản phẩm gen",
  classified_as:"Phân loại là",
  inheritance_type_of:"Kiểu di truyền",
  occurs_in:"Xảy ra tại"
};
const state = {bundle:null,config:null,cases:[],schemas:[],detectedCheckpoints:[],view:"io",selected:0,mode:"global",time:0,playing:false,speed:1,step:-1,matrix:false,matrixSort:"xray",pending:null,ack:null,positions:{},drag:null,edges:[],evidencePage:0,dimension:0,featureFocus:'head',linkView:'network',sourceRank:0,stopAt:null,started:false,reduced:matchMedia("(prefers-reduced-motion: reduce)").matches};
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
  const verbs={
    "mouth of the watercourse":["đổ vào","không đổ vào"],
    "located in or next to body of water":["nằm trong hoặc cạnh","không nằm trong hoặc cạnh"],
    developer:["được phát triển bởi","không được phát triển bởi"],
    publisher:["được phát hành bởi","không được phát hành bởi"],
    manufacturer:["được sản xuất bởi","không được sản xuất bởi"],
    "mountain range":["thuộc dãy núi","không thuộc dãy núi"],
    operator:["được vận hành bởi","không được vận hành bởi"],
    movement:["gắn với trào lưu","không gắn với trào lưu"],
    "participant of":["tham gia","không tham gia"],
    "heritage designation":["được công nhận là","không được công nhận là"],
    author:["được viết bởi","không được viết bởi"],
    "stock exchange":["được niêm yết trên","không được niêm yết trên"],
    "director of photography":["có đạo diễn hình ảnh là","không có đạo diễn hình ảnh là"],
    employer:["làm việc cho","không làm việc cho"],
    "production company":["được sản xuất bởi","không được sản xuất bởi"],
    "award received":["nhận giải thưởng","không nhận giải thưởng"],
    "cast member":["có diễn viên","không có diễn viên"],
    "cause of death":["qua đời vì","không qua đời vì"],
    "member of sports team":["là thành viên đội","không là thành viên đội"],
    "parent organization":["có tổ chức mẹ là","không có tổ chức mẹ là"],
    "product or material produced":["sản xuất","không sản xuất"],
    producer:["được sản xuất bởi","không được sản xuất bởi"],
    industry:["hoạt động trong ngành","không hoạt động trong ngành"],
    "material used":["được làm từ","không được làm từ"],
    "present in work":["xuất hiện trong","không xuất hiện trong"],
    "ethnic group":["thuộc dân tộc","không thuộc dân tộc"],
    "parent taxon":["có phân loại cha là","không có phân loại cha là"],
    causative_agent_of:["được gây ra bởi","không được gây ra bởi"],
    ingredient_of:["có thành phần là","không có thành phần là"],
    is_normal_tissue_origin_of_disease:["khởi phát từ mô","không khởi phát từ mô"],
    is_primary_anatomic_site_of_disease:["có vị trí giải phẫu chính tại","không có vị trí giải phẫu chính tại"],
    gene_found_in_organism:["chứa gen/protein","không chứa gen/protein"],
    gene_plays_role_in_process:["là quá trình sinh học có vai trò của gen/protein","không phải quá trình sinh học có vai trò của gen/protein"],
    biological_process_involves_gene_product:["liên quan đến sản phẩm gen","không liên quan đến sản phẩm gen"],
    classified_as:["là phân loại sinh học của","không là phân loại sinh học của"],
    inheritance_type_of:["có kiểu di truyền là","không có kiểu di truyền là"],
    occurs_in:["là vị trí/sinh vật xảy ra của","không là vị trí/sinh vật xảy ra của"]
  };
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
  state.playing=false;state.config=next;$("app").classList.add("busy");renderCards();renderPlayer();renderIOFooter();
  tell("streamlit:setComponentValue",{dataType:"json",value:{id:state.pending,action:"run",config:next}});
  notify("Đang cập nhật mạng suy luận…");
}
function receive(args){
  if(!args.bundle)return;
  const changed=state.ack!==args.ack;
  const oldSelected=state.bundle?prop().id:null;
  state.bundle=args.bundle;state.cases=args.cases;state.schemas=args.available_schemas;
  state.logInsights=args.log_insights||null;
  state.detectedCheckpoints=args.detected_checkpoints||[];
  const ckptList=$("checkpointOptions");
  if(ckptList)ckptList.innerHTML=state.detectedCheckpoints.map(p=>`<option value="${esc(p)}"></option>`).join("");
  if(changed||!state.config){
    state.config=clone(args.config);state.ack=args.ack;state.pending=null;$("app").classList.remove("busy");
    state.selected=Math.max(0,trace().propositions.findIndex(p=>p.id===oldSelected));
    state.positions={};
    syncIODraftFromConfig();
    if(args.error){ioState.autoPlayAfterRun=false;ioState.awaitingResult=false;notify(args.error,true);}else{$("toast").hidden=true;}
  }
  const backend=state.bundle.global.backend,meta=state.bundle.global.metadata||{};
  if(backend==="checkpoint"){
    const devF1=typeof meta.dev_f1==="number"?` · dev F1 ${(meta.dev_f1*100).toFixed(2)}%`:"";
    const modelName=meta.checkpoint_name||"checkpoint";
    const backbone=meta.encoder_name||"BERT";
    if(meta.zero_shot_verified===true){
      $("sourceBadge").textContent="Checkpoint · Zero-shot";
      $("sourceBadge").className="source-badge checkpoint zero-shot";
      $("sourceBadge").title=`${modelName} (${backbone}${devF1}) — Toàn bộ nhãn ứng viên đều chưa từng thấy khi huấn luyện.`;
    }else if(Array.isArray(meta.seen_candidate_labels)&&meta.seen_candidate_labels.length>0){
      $("sourceBadge").textContent="Checkpoint · Đã học";
      $("sourceBadge").className="source-badge checkpoint seen";
      $("sourceBadge").title=`${modelName} (${backbone}${devF1}) — Nhãn có trong tập train: ${meta.seen_candidate_labels.join(", ")}.`;
    }else{
      $("sourceBadge").textContent="Checkpoint G-NSR";
      $("sourceBadge").className="source-badge checkpoint";
      $("sourceBadge").title=`Trọng số checkpoint G-NSR đã được nạp (${modelName}${devF1}).`;
    }
  }else{
    $("sourceBadge").textContent="Mô phỏng";
    $("sourceBadge").className="source-badge";
    $("sourceBadge").title="Encoder từ khóa minh họa; chưa nạp trọng số huấn luyện.";
  }
  const matchedCase=state.cases.some(c=>c.name===state.config.case_name);
  const customOpt=!matchedCase&&state.config.case_name?`<option value="__custom__" selected disabled hidden>${esc(state.config.case_name)}</option>`:"";
  const optHTML=c=>`<option value="${state.cases.indexOf(c)}" ${c.name===state.config.case_name?"selected":""}>${esc(c.name)}</option>`;
  const mainCases=state.cases.filter(c=>c.category!=="error"),errCases=state.cases.filter(c=>c.category==="error");
  $("caseSelect").innerHTML=customOpt
    +(mainCases.length?`<optgroup label="Thành công &amp; Minh họa">${mainCases.map(optHTML).join("")}</optgroup>`:"")
    +(errCases.length?`<optgroup label="Phân tích lỗi thực tế (từ Log)">${errCases.map(optHTML).join("")}</optgroup>`:"");
  if(!state.started){state.started=true;if(state.view==="pipeline"){state.stopAt=STEP_SECONDS-.001;state.playing=!state.reduced;}}
  if(changed&&ioState.autoPlayAfterRun&&!args.error){
    ioState.autoPlayAfterRun=false;
    const targetId=ioState.activeCardId||trace().evidence[0]?.id;
    startLivePipeline(winningPropIndexForCard(targetId),true);
    return;
  }
  renderIOWorkbench();renderCards();renderScene();renderInspector();renderPlayer();resize();
  if(changed&&ioState.awaitingResult&&!args.error&&state.view==="io"){
    ioState.awaitingResult=false;
    openOutputDialog();
  }
}
window.addEventListener("message",event=>{if(event.source===parent&&event.data?.type==="streamlit:render")receive(event.data.args);});

function finishScene(){state.playing=false;state.stopAt=null;state.time=(Math.max(0,state.step)+1)*STEP_SECONDS-.001;}
function selectProp(index){const previous=state.step===5&&state.linkView!=="pair"&&!state.matrix?positionNodes(visibleNodes()):null;finishScene();state.selected=index;state.sourceRank=0;const cardIndex=state.config.cards.findIndex(c=>c.id===prop().evidence_id);state.evidencePage=Math.floor(Math.max(0,cardIndex)/cardsPerPage());renderInspector();renderScene(false);renderCards();if(previous&&!state.reduced){$("sceneContent").querySelectorAll('[data-node]').forEach(el=>{const prior=previous[+el.dataset.node];if(prior)el.animate([{transform:`translate(${prior.x-Number(el.dataset.x)}px,${prior.y-Number(el.dataset.y)}px)`},{transform:'translate(0,0)'}],{duration:480,easing:'cubic-bezier(.2,.8,.2,1)'});});$("sceneContent").querySelector('.scene-wires').animate([{opacity:0},{opacity:0,offset:.45},{opacity:1}],{duration:480});}}
function selectEvidence(id){const index=trace().propositions.findIndex(p=>p.evidence_id===id&&p.positive);if(index>=0)selectProp(index);}
function setMode(mode){finishScene();state.mode=mode;renderScene(false);renderInspector();renderCards();renderIOFooter();renderTaggerStage(false);renderIOOutput();}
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
function classifyPropositionTruth(t){
  const predByEv=Object.fromEntries(t.evidence.map((e,ei)=>[e.id,t.predictions[ei]?.relation]));
  return t.propositions.map(p=>p.relation===predByEv[p.evidence_id]?p.positive:!p.positive);
}
function classifyPropositionGoldTruth(t){
  const refByEv=Object.fromEntries(t.evidence.map((e,ei)=>{
    const g=typeof goldForEvidence==='function'?goldForEvidence(t,ei):null;
    const ref=(g&&t.relations.includes(g))?g:t.predictions[ei]?.relation;
    return [e.id,ref];
  }));
  return t.propositions.map(p=>p.relation===refByEv[p.evidence_id]?p.positive:!p.positive);
}
function matrixIndices(t,truth){
  const size=t.propositions.length;
  if(size<=48)return [...Array(size).keys()];
  const trueIdx=[],falseIdx=[];
  for(let i=0;i<size;i++)(truth[i]?trueIdx:falseIdx).push(i);
  const half=24;
  return [...trueIdx.slice(0,half),...falseIdx.slice(0,half)];
}
function quadrantStats(W,truth,rowTrue,colTrue){
  let sum=0,count=0,high=0;
  for(let i=0;i<W.length;i++){
    if(truth[i]!==rowTrue)continue;
    for(let j=0;j<W[i].length;j++){
      if(i===j||truth[j]!==colTrue)continue;
      const w=W[i][j];
      sum+=w;count++;if(w>.5)high++;
    }
  }
  return {mean:count?sum/count:0,count,high};
}
function matrixScene(){
  const t=trace();
  const hasAnyGold=t.evidence.some((_,ei)=>{
    const g=typeof goldForEvidence==='function'?goldForEvidence(t,ei):null;
    return g&&t.relations.includes(g);
  });
  let sortMode=state.matrixSort||'xray';
  if(!hasAnyGold&&sortMode==='gold')sortMode='xray';
  const truth=sortMode==='gold'?classifyPropositionGoldTruth(t):classifyPropositionTruth(t);
  const baseIndices=matrixIndices(t,truth);
  const linkTabs=[{value:'pair',label:'Một liên kết'},{value:'network',label:'Cả mạng'},{value:'matrix',label:'Ma trận X-Ray'}];
  const sortTabs=hasAnyGold
    ?[{value:'xray',label:'Dự đoán (T̂/F̂)'},{value:'gold',label:'Nhãn chuẩn (T*/F*)'},{value:'index',label:'Thứ tự p1..pK'}]
    :[{value:'xray',label:'X-Ray (T / F)'},{value:'index',label:'Thứ tự p1..pK'}];
  let out=sceneTabs(linkTabs,'linkView',20,5,128,8)
    +(hasAnyGold?sceneTabs(sortTabs,'matrixSort',610,5,118,6):sceneTabs(sortTabs,'matrixSort',684,5,136,8));

  if(sortMode==='index'){
    const n=baseIndices.length,size=356,cell=size/n,x=(1000-size)/2,y=84;
    out+=text(500,66,`Ma trận liên kết theo thứ tự gốc (${n} mệnh đề)`,13,COLOR.muted,"middle",'class="xray-txt"');
    out+=`<rect x="${x-2}" y="${y-2}" width="${size+4}" height="${size+4}" rx="4" fill="var(--bg)" stroke="var(--border)"/>`;
    baseIndices.forEach((i,row)=>{
      if(n<=24||i===state.selected){
        out+=text(x-10,y+row*cell+cell*.68,`p${i+1}`,Math.min(11,cell*.7),i===state.selected?COLOR.accent:COLOR.muted,"end",'class="svg-mono xray-txt"');
      }
      baseIndices.forEach((j,col)=>{
        const w=t.weights[i][j];
        const isSelf=i===j;
        const fill=isSelf?"var(--border)":COLOR.accent;
        const op=isSelf?.35:(.04+.9*w);
        out+=`<rect class="matrix-cell" data-target="${i}" data-source="${j}" x="${x+col*cell+.8}" y="${y+row*cell+.8}" width="${Math.max(1,cell-1.6)}" height="${Math.max(1,cell-1.6)}" rx="1.5" fill="${fill}" fill-opacity="${op.toFixed(3)}" role="button" tabindex="0" aria-label="p${i+1} tới p${j+1}, trọng số ${fmt(w)}"><title>p${i+1} → p${j+1}: ${fmt(w)}</title></rect>`;
      });
    });
    out+=text(500,476,"Hàng i → cột j · Đường chéo Wᵢᵢ = 0 · Bấm ô bất kỳ để xem cặp mệnh đề",12.5,COLOR.muted,"middle",'class="xray-txt"');
    return out;
  }

  const trueIdx=baseIndices.filter(i=>truth[i]),falseIdx=baseIndices.filter(i=>!truth[i]);
  const ordered=[...trueIdx,...falseIdx],n=ordered.length,split=trueIdx.length;
  const x=74,y=86,size=356,cell=size/n,splitPx=split*cell;
  const isGoldMode=sortMode==='gold';
  const tTag=isGoldMode?'T*':'T̂',fTag=isGoldMode?'F*':'F̂';

  // Axis headers for T and F blocks
  if(split>0){
    out+=text(x+splitPx/2,y-12,`${tTag} · Đúng (${split})`,11.5,COLOR.accent,"middle",'class="svg-mono xray-txt" font-weight="600"');
    out+=text(x-42,y+splitPx/2+4,tTag,12,COLOR.accent,"middle",'class="svg-mono xray-txt" font-weight="700"');
  }
  if(n-split>0){
    out+=text(x+splitPx+(size-splitPx)/2,y-12,`${fTag} · Sai (${n-split})`,11.5,COLOR.negative,"middle",'class="svg-mono xray-txt" font-weight="600"');
    out+=text(x-42,y+splitPx+(size-splitPx)/2+4,fTag,12,COLOR.negative,"middle",'class="svg-mono xray-txt" font-weight="700"');
  }
  out+=`<rect x="${x-2}" y="${y-2}" width="${size+4}" height="${size+4}" rx="4" fill="var(--bg)" stroke="var(--border)"/>`;

  ordered.forEach((i,row)=>{
    const rT=truth[i];
    if(n<=24||i===state.selected){
      out+=text(x-7,y+row*cell+cell*.68,`p${i+1}`,Math.min(10,cell*.68),i===state.selected?COLOR.text:(rT?COLOR.accent:COLOR.negative),"end",'class="svg-mono xray-txt"');
    }
    ordered.forEach((j,col)=>{
      const cT=truth[j],w=t.weights[i][j],isSelf=i===j,isTF=rT&&!cT;
      let fill,op;
      if(isSelf){fill="var(--border)";op=.3;}
      else if(isTF){
        if(w>.5){fill="var(--signal-error)";op=.35+.6*w;}
        else if(w>.08){fill=COLOR.negative;op=.25+.65*w;}
        else{fill=COLOR.accent;op=.03+.85*w;}
      }else{
        fill=COLOR.accent;
        op=.03+.91*w;
      }
      out+=`<rect class="matrix-cell" data-target="${i}" data-source="${j}" x="${x+col*cell+.6}" y="${y+row*cell+.6}" width="${Math.max(1,cell-1.2)}" height="${Math.max(1,cell-1.2)}" rx="1.2" fill="${fill}" fill-opacity="${op.toFixed(3)}" role="button" tabindex="0" aria-label="p${i+1} tới p${j+1}, trọng số ${fmt(w)}"><title>p${i+1} (${rT?tTag:fTag}) → p${j+1} (${cT?tTag:fTag}): ${w.toFixed(4)}</title></rect>`;
    });
  });

  if(split>0&&split<n){
    out+=`<line x1="${x+splitPx}" y1="${y-4}" x2="${x+splitPx}" y2="${y+size+4}" stroke="var(--wire-strong)" stroke-width="1.2" stroke-dasharray="4 3"/>`;
    out+=`<line x1="${x-4}" y1="${y+splitPx}" x2="${x+size+4}" y2="${y+splitPx}" stroke="var(--wire-strong)" stroke-width="1.2" stroke-dasharray="4 3"/>`;
    const tfFrameColor=quadrantStats(t.weights,truth,true,false).mean>=.08?"var(--signal-error)":COLOR.negative;
    out+=`<rect x="${x+splitPx+.5}" y="${y+.5}" width="${Math.max(1,size-splitPx-1)}" height="${Math.max(1,splitPx-1)}" fill="none" stroke="${tfFrameColor}" stroke-width="1.4" stroke-dasharray="4 3" pointer-events="none"/>`;
  }

  // Right X-Ray 4-quadrant breakdown panel
  const sTT=quadrantStats(t.weights,truth,true,true);
  const sTF=quadrantStats(t.weights,truth,true,false);
  const sFT=quadrantStats(t.weights,truth,false,true);
  const sFF=quadrantStats(t.weights,truth,false,false);
  const px=472,pw=504,cw=244,ch=126,gap=16;
  const heading=isGoldMode?"X-Ray · Đối chiếu Nhãn chuẩn (T* / F*)":"X-Ray · Bảng chân trị kéo theo (Hình 5)";
  out+=text(px,72,heading,14,COLOR.text,"start",'class="xray-txt" font-weight="650"');
  const tfBroken=sTF.mean>=.08||sTF.high>0;
  const cards=[
    {title:`${tTag} → ${tTag}`,val:sTT.mean,sub:"Đúng kéo theo Đúng",col:COLOR.accent,gx:px,gy:86,forbidden:false,broken:false},
    {title:`${tTag} → ${fTag} (Bị cấm)`,val:sTF.mean,sub:tfBroken?`Vi phạm: ${sTF.high}/${sTF.count} ô > 0.5 (sụp đổ)`:"Đúng ↛ Sai (triệt tiêu)",col:tfBroken?"var(--signal-error)":COLOR.negative,gx:px+cw+gap,gy:86,forbidden:true,broken:tfBroken},
    {title:`${fTag} → ${tTag}`,val:sFT.mean,sub:"Principle of Explosion",col:COLOR.accent,gx:px,gy:86+ch+gap,forbidden:false,broken:false},
    {title:`${fTag} → ${fTag}`,val:sFF.mean,sub:"Principle of Explosion",col:COLOR.accent,gx:px+cw+gap,gy:86+ch+gap,forbidden:false,broken:false},
  ];
  cards.forEach(c=>{
    const border=c.forbidden?(c.broken?"var(--signal-error)":COLOR.negative):"var(--border)";
    const badgeFill=c.forbidden?"var(--bg)":"var(--elevated)";
    const titleCol=c.forbidden?(c.broken?"var(--signal-error)":COLOR.negative):COLOR.text;
    const numCol=c.forbidden?(c.broken?"var(--signal-error)":COLOR.negative):COLOR.accent;
    out+=`<g>
      <rect x="${c.gx}" y="${c.gy}" width="${cw}" height="${ch}" rx="6" fill="${badgeFill}" stroke="${border}" stroke-width="${c.forbidden?1.5:1}" ${c.forbidden?'stroke-dasharray="4 3"':''}/>
      <text x="${c.gx+14}" y="${c.gy+25}" fill="${titleCol}" font-size="12" font-weight="650" class="svg-mono xray-txt">${esc(c.title)}</text>
      <text x="${c.gx+14}" y="${c.gy+64}" fill="${numCol}" font-size="27" font-weight="700" class="svg-mono xray-txt">${c.val.toFixed(4)}</text>
      <rect x="${c.gx+14}" y="${c.gy+80}" width="${cw-28}" height="5" rx="2.5" fill="var(--border)"/>
      <rect x="${c.gx+14}" y="${c.gy+80}" width="${Math.max(2,(cw-28)*Math.max(0,Math.min(1,c.val))).toFixed(1)}" height="5" rx="2.5" fill="${c.col}"/>
      <text x="${c.gx+14}" y="${c.gy+107}" fill="${c.broken?"var(--signal-error)":COLOR.muted}" font-size="11" class="xray-txt">${esc(c.sub)}</text>
    </g>`;
  });

  let insightTop,insightBot;
  if(state.mode==="local"){
    insightTop="Chế độ Từng câu chỉ giữ liên kết nội câu (chỉ số đường chéo khối câu).";
    insightBot="Chuyển sang Cả hồ sơ để quan sát đủ Principle of Explosion toàn batch.";
  }else if(sTF.mean>=.15){
    insightTop=`Cảnh báo sụp đổ logic: khối cấm ${tTag} → ${fTag} bật sáng (${sTF.high}/${sTF.count} ô > 0.5).`;
    insightBot="Nhiều ứng viên bật dương hoặc đoán sai tự tin khiến đồ thị khuếch đại lỗi (Confirmation Bias).";
  }else if(sTF.mean<.08){
    insightTop=`Khối ${tTag} → ${fTag} tối sẫm gần 0 trong khi 3 khối còn lại tiến sát 1.`;
    insightBot="Mệnh đề Sai kích hoạt mọi mệnh đề khác; mệnh đề Đúng chặn kéo theo Sai.";
  }else{
    insightTop=`Các ô ${tTag} → ${fTag} mở rải rác (TB = ${sTF.mean.toFixed(4)}, ${sTF.high}/${sTF.count} ô > 0.5).`;
    insightBot="Chuyển Dự đoán / Nhãn chuẩn để kiểm tra nơi trọng số kéo theo bị rò rỉ.";
  }
  out+=`<rect x="${px}" y="366" width="${pw}" height="76" rx="6" fill="var(--elevated)" stroke="${sTF.mean>=.15&&state.mode!=='local'?'var(--signal-error)':'var(--border)'}"/>`;
  out+=text(px+16,396,insightTop,12,sTF.mean>=.15&&state.mode!=='local'?"var(--signal-error)":COLOR.text,"start",'class="xray-txt" font-weight="550"');
  out+=text(px+16,421,insightBot,11,COLOR.muted,"start",'class="xray-txt"');
  out+=text(500,476,`Hàng i → cột j · ${isGoldMode?"Nhãn T*/F* theo Nhãn chuẩn":"Nhãn T̂/F̂ theo quan hệ thắng từng câu"} · Bấm ô bất kỳ để inspect`,12,COLOR.muted,"middle",'class="xray-txt"');
  return out;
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
  $("matrixBtn").style.color=(state.matrix||state.linkView==="matrix")&&state.step===5?COLOR.accent:"";state.edges=[];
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
  document.querySelector('.canvas-wrap').querySelectorAll('[data-view-key]').forEach(el=>activate(el,()=>{finishScene();state[el.dataset.viewKey]=el.dataset.viewValue;if(el.dataset.viewKey==='linkView')state.matrix=(el.dataset.viewValue==='matrix');renderScene(false);renderInspector();}));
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
    const action=()=>{state.selected=+el.dataset.target;const src=+el.dataset.source;notify(`p${state.selected+1} → p${src+1} · W = ${trace().weights[state.selected][src].toFixed(4)}`);renderInspector();renderScene(false);};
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
$("schemaSearch").oninput=renderSchemaOptions;$("backendSelect").onchange=()=>{const isCkpt=$("backendSelect").value==="checkpoint";$("checkpointFields").hidden=!isCkpt;if(isCkpt&&!$("checkpointPath").value.trim()&&state.detectedCheckpoints.length)$("checkpointPath").value=state.detectedCheckpoints[0];};
$("schemaUpload").onchange=async ev=>{const file=ev.target.files[0];if(!file)return;if(file.size>1_000_000){notify("Schema quá lớn (tối đa 1 MB).",true);return;}try{const rows=JSON.parse(await file.text());if(!Array.isArray(rows)||rows.length<2||rows.length>200||rows.some(s=>!s||typeof s.relation!=="string"||typeof s.positive_template!=="string"||typeof s.negative_template!=="string"))throw Error("Schema cần danh sách relation, positive_template, negative_template.");settingsSchemas=rows;selectedRelations=new Set(rows.slice(0,15).map(s=>s.relation));renderSchemaOptions();}catch(error){notify(error.message,true);}ev.target.value="";};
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
$("matrixBtn").onclick=()=>{state.matrix=!state.matrix;state.linkView=state.matrix?"matrix":"network";setTime(6*STEP_SECONDS-.001);renderScene();};
$("settingsBtn").onclick=openSettings;$("detailsBtn").onclick=details;$("addBtn").onclick=()=>openEdit();
$("caseSelect").onchange=ev=>{const idx=+ev.target.value;if(Number.isNaN(idx)||!state.cases[idx])return;const c=state.cases[idx],next=clone(state.config);next.case_name=c.name;next.use_type_constraints=true;next.cards=c.evidence.map((marked,i)=>({id:`E${i+1}`,marked,active:true,gold:(c.golds||[])[i]||null}));next.schemas=c.relations.map(r=>state.schemas.find(s=>s.relation===r));state.positions={};setTime(0);requestRun(next);};
$("exportBtn").onclick=()=>{const blob=new Blob([JSON.stringify({...state.bundle,config:state.config},null,2)],{type:"application/json"}),url=URL.createObjectURL(blob),a=document.createElement("a");a.href=url;a.download="gnsr-trace.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
document.querySelectorAll(".close-dialog").forEach(b=>b.onclick=()=>b.closest("dialog").close());
document.querySelectorAll("dialog").forEach(d=>d.addEventListener("click",ev=>{if(ev.target===d){const r=d.getBoundingClientRect();if(ev.clientX<r.left||ev.clientX>r.right||ev.clientY<r.top||ev.clientY>r.bottom)d.close();}}));
document.querySelector(".brand").onclick=ev=>{ev.preventDefault();setTime(0);};
window.addEventListener("keydown",ev=>{if(state.view!=="pipeline")return;if(["INPUT","TEXTAREA","SELECT"].includes(document.activeElement?.tagName)||document.querySelector("dialog[open]"))return;if(ev.key===" "&&document.activeElement?.closest("button,[role=button],a"))return;if(ev.key===" "){ev.preventDefault();play();}if(ev.key==="ArrowRight"){ev.preventDefault();goStep(Math.min(STEPS.length-1,state.step+1));}if(ev.key==="ArrowLeft"){ev.preventDefault();goStep(Math.max(0,state.step-1));}});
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
initIO();setView("io");
tell("streamlit:componentReady",{apiVersion:1});resize();
document.fonts.ready.then(()=>{if(state.bundle)renderScene(false);});
