/* Live Demo I/O Studio — interactive Head/Tail token tagger + live 10-step launch. */
"use strict";

const ioState = {
  cards: [],
  schemas: [],
  activeCardId: null,
  brush: "H",
  dirty: false,
  pickerOpen: false,
  repoTab: "all",
  autoPlayAfterRun: false,
  awaitingResult: false,
  drag: null,
  justTaggedRange: null,
  useTypeConstraints: true,
  useDuality: true,
  outputView: "cards",
  modalCardId: null,
  logDomainFilter: "all",
  editingText: false,
};

const REFERENCE_TRAIN_SET = new Set([
  "after a work by","applies to jurisdiction","architect","characters","child","competition class",
  "composer","constellation","contains administrative territorial entity","country","country of citizenship",
  "country of origin","crosses","developer","director","distributor","father","field of work","followed by",
  "follows","genre","has part","head of government","headquarters location","instance of","instrument",
  "language of work or name","league","licensed to broadcast to","located in or next to body of water",
  "located in the administrative territorial entity","located on terrain feature","location",
  "location of formation","main subject","manufacturer","member of","member of political party",
  "military branch","military rank","mother","mouth of the watercourse","nominated for","notable work",
  "occupant","occupation","operating system","original broadcaster","original language of film or TV show",
  "original network","owned by","part of","participant","participating team","performer",
  "place served by transport hub","platform","position held","position played on team / speciality",
  "publisher","record label","religion","residence","said to be the same as","screenwriter","sibling",
  "sport","sports season of league or competition","spouse","subsidiary","successful candidate",
  "taxon rank","tributary","voice type","winner","work location",
]);

function isDesktopRelationSplit(){
  return window.innerWidth > 760;
}

function openOutputDialog(tab = null){
  if(tab) ioState.outputView = tab;
  if(ioState.activeCardId) ioState.modalCardId = ioState.activeCardId;
  const dlg = $("ioOutputDialog");
  if(!dlg) return;
  renderIOOutput();
  if(!dlg.open) dlg.showModal();
}

function closeOutputDialog(){
  const dlg = $("ioOutputDialog");
  if(dlg && dlg.open) dlg.close();
}

function flashOutputReady(){
  const btn = $("ioOpenOutputBtn");
  if(!btn) return;
  btn.classList.remove("is-fresh");
  void btn.offsetWidth;
  btn.classList.add("is-fresh");
}

const IO_RESERVED = ["[HEAD]","[/HEAD]","[TAIL]","[/TAIL]","[SEP]","[CLS]","[PAD]","[MASK]","[UNK]"];

function seenTrainInfo(){
  const meta = state.bundle?.global?.metadata;
  if(state.bundle?.global?.backend === "checkpoint" && Array.isArray(meta?.train_labels)){
    return {set: new Set(meta.train_labels), isRef: false};
  }
  return {set: REFERENCE_TRAIN_SET, isRef: true};
}

function seenTrainSet(){
  return seenTrainInfo().set;
}

function schemaTagKind(relation){
  return seenTrainSet().has(relation) ? "seen" : "zs";
}

function validateMarkedClient(raw){
  const text = String(raw || "").trim();
  if(!text || text.length > 4000) return {ok:false, error:"Mỗi câu cần từ 1 đến 4.000 ký tự."};
  for(const m of ["[H]","[/H]","[T]","[/T]"]){
    const count = text.split(m).length - 1;
    if(count !== 1) return {ok:false, error:`Cần chọn đủ 1 HEAD và 1 TAIL trong câu.`};
  }
  for(const tok of IO_RESERVED){
    if(text.includes(tok)) return {ok:false, error:`Câu chứa token dành riêng ${tok}.`};
  }
  const matches = [...text.matchAll(/\[([HT])\]([\s\S]*?)\[\/\1\]/g)];
  if(matches.length !== 2 || new Set(matches.map(m => m[1])).size !== 2){
    return {ok:false, error:"Thẻ HEAD và TAIL không được lồng nhau."};
  }
  const entities = Object.fromEntries(matches.map(m => [m[1], m[2].trim()]));
  if(!entities.H || !entities.T || /[[\]]/.test(entities.H) || /[[\]]/.test(entities.T)){
    return {ok:false, error:"Thực thể HEAD/TAIL không được rỗng hoặc chứa dấu [ ]."};
  }
  return {ok:true, text, head:entities.H, tail:entities.T};
}

function parseMarkedToSpans(marked){
  const src = String(marked || "");
  let plain = "", headSpan = null, tailSpan = null;
  const re = /\[([HT])\]([\s\S]*?)\[\/\1\]/g;
  let last = 0, m;
  while((m = re.exec(src)) !== null){
    plain += src.slice(last, m.index).replace(/\[\/?[HT]\]/g, "");
    const start = plain.length;
    const inner = m[2].replace(/\[\/?[HT]\]/g, "");
    plain += inner;
    const end = plain.length;
    if(inner.trim()){
      if(m[1] === "H" && !headSpan) headSpan = {start, end};
      if(m[1] === "T" && !tailSpan) tailSpan = {start, end};
    }
    last = re.lastIndex;
  }
  plain += src.slice(last).replace(/\[\/?[HT]\]/g, "");
  return {plain, headSpan, tailSpan};
}

function buildMarkedFromSpans(plain, headSpan, tailSpan){
  const inserts = [];
  if(headSpan && headSpan.end > headSpan.start){
    inserts.push({pos: headSpan.start, tag: "[H]", order: 1});
    inserts.push({pos: headSpan.end, tag: "[/H]", order: 0});
  }
  if(tailSpan && tailSpan.end > tailSpan.start){
    inserts.push({pos: tailSpan.start, tag: "[T]", order: 1});
    inserts.push({pos: tailSpan.end, tag: "[/T]", order: 0});
  }
  inserts.sort((a, b) => (b.pos - a.pos) || (a.order - b.order));
  let out = plain;
  for(const ins of inserts){
    out = out.slice(0, ins.pos) + ins.tag + out.slice(ins.pos);
  }
  return out;
}

function tokenizePlain(plain){
  const tokens = [];
  const re = /\S+/g;
  let m;
  while((m = re.exec(plain)) !== null){
    const raw = m[0], base = m.index;
    const parts = raw.match(/^([(\["'“‘]*)(.*?)([.,;:!?)\]"'”’]*)$/);
    const lead = parts ? parts[1] : "";
    const core = parts ? parts[2] : raw;
    const trail = parts ? parts[3] : "";
    if(core){
      tokens.push({
        idx: tokens.length,
        text: core,
        start: base + lead.length,
        end: base + lead.length + core.length,
        lead,
        trail,
      });
    }else{
      tokens.push({idx: tokens.length, text: raw, start: base, end: base + raw.length, lead: "", trail: ""});
    }
  }
  return tokens;
}

function spansOverlap(a, b){
  return !!(a && b && a.start < b.end && b.start < a.end);
}

function activeCard(){
  return ioState.cards.find(c => c.id === ioState.activeCardId) || ioState.cards[0] || null;
}

function ioAllSchemas(){
  const map = new Map();
  for(const s of state.schemas || []) map.set(s.relation, s);
  for(const s of state.config?.schemas || []) if(!map.has(s.relation)) map.set(s.relation, s);
  for(const s of ioState.schemas || []) if(!map.has(s.relation)) map.set(s.relation, s);
  return [...map.values()];
}

function markIODirty(){
  ioState.dirty = true;
  renderIOFooter();
  const card = activeCard();
  if(card){
    const {plain, headSpan, tailSpan} = parseMarkedToSpans(card.marked);
    renderSpanSummary(plain, headSpan, tailSpan);
    requestAnimationFrame(() => drawIOArc(false));
  }
}

function setEditingSentence(open, focusInput = false){
  ioState.editingText = !!open;
  const ta = $("ioSentenceInput");
  if(focusInput && ta){
    ta.focus();
  }
  requestAnimationFrame(() => drawIOArc(false));
}

function syncIODraftFromConfig(){
  if(!state.config) return;
  ioState.cards = clone(state.config.cards || []);
  ioState.schemas = clone(state.config.schemas || []);
  ioState.useTypeConstraints = state.config.use_type_constraints !== false;
  const keep = ioState.cards.find(c => c.id === ioState.activeCardId);
  ioState.activeCardId = keep ? keep.id : (ioState.cards.find(c => c.active)?.id || ioState.cards[0]?.id || null);
  ioState.dirty = false;
  ioState.justTaggedRange = null;
  if(ioState.awaitingResult){
    requestAnimationFrame(flashOutputReady);
  }
  const card = activeCard();
  const plain = card ? parseMarkedToSpans(card.marked).plain : "";
  if($("ioSentenceInput") && card){
    $("ioSentenceInput").value = plain;
  }
  setEditingSentence(!plain.trim(), false);
}

function setBrush(kind){
  ioState.brush = kind === "T" ? "T" : "H";
  $("ioBrushHead")?.classList.toggle("active", ioState.brush === "H");
  $("ioBrushTail")?.classList.toggle("active", ioState.brush === "T");
  $("ioBrushHead")?.setAttribute("aria-pressed", String(ioState.brush === "H"));
  $("ioBrushTail")?.setAttribute("aria-pressed", String(ioState.brush === "T"));
  if($("ioTaggerStage")) $("ioTaggerStage").dataset.brush = ioState.brush;
}

function renderSentenceTabs(){
  const tabsEl = $("ioSentenceTabs"), addBtn = $("ioNewSentenceBtn");
  if(!tabsEl) return;
  tabsEl.innerHTML = ioState.cards.map(c => {
    const isCur = c.id === ioState.activeCardId;
    return `<div class="io-stab ${isCur ? "current" : ""} ${c.active ? "" : "muted-card"}">
      <button type="button" class="io-stab-dot ${c.active ? "on" : ""}" data-io-toggle="${esc(c.id)}" title="${c.active ? "Đang bật trong lô (bấm để tắt)" : "Đang tắt (bấm để bật)"}" aria-label="Bật/tắt ${esc(c.id)}"></button>
      <button type="button" class="io-stab-label" data-io-pick="${esc(c.id)}" role="tab" aria-selected="${isCur}">${esc(c.id)}</button>
      ${ioState.cards.length > 1 ? `<button type="button" class="io-stab-del" data-io-del="${esc(c.id)}" aria-label="Xóa ${esc(c.id)}" title="Xóa ${esc(c.id)}">×</button>` : ""}
    </div>`;
  }).join("");
  if(addBtn) addBtn.disabled = ioState.cards.length >= 8 || !!state.pending;
  const soloBtn = $("ioSoloSentenceBtn");
  if(soloBtn){
    const activeCnt = ioState.cards.filter(c => c.active).length;
    const cur = activeCard();
    soloBtn.hidden = !(activeCnt > 1 || (cur && !cur.active));
  }

  tabsEl.querySelectorAll("[data-io-pick]").forEach(btn => btn.onclick = () => {
    ioState.activeCardId = btn.dataset.ioPick;
    ioState.justTaggedRange = null;
    const card = activeCard();
    const plain = card ? parseMarkedToSpans(card.marked).plain : "";
    if($("ioSentenceInput") && card){
      $("ioSentenceInput").value = plain;
    }
    setEditingSentence(!plain.trim(), !plain.trim());
    renderSentenceTabs();
    renderTaggerStage(true);
    renderIOFooter();
    highlightActiveOutputCard(true);
  });

  tabsEl.querySelectorAll("[data-io-toggle]").forEach(btn => btn.onclick = () => {
    const card = ioState.cards.find(c => c.id === btn.dataset.ioToggle);
    if(!card) return;
    if(card.active && ioState.cards.filter(c => c.active).length <= 1){
      notify("Cần giữ ít nhất 1 câu đang bật.", true);
      return;
    }
    card.active = !card.active;
    markIODirty();
    renderSentenceTabs();
  });

  tabsEl.querySelectorAll("[data-io-del]").forEach(btn => btn.onclick = () => {
    if(ioState.cards.length <= 1) return;
    const next = ioState.cards.filter(c => c.id !== btn.dataset.ioDel);
    if(!next.some(c => c.active)) next[0].active = true;
    ioState.cards = next;
    if(!ioState.cards.some(c => c.id === ioState.activeCardId)){
      ioState.activeCardId = ioState.cards[0].id;
    }
    const card = activeCard();
    const plain = card ? parseMarkedToSpans(card.marked).plain : "";
    if($("ioSentenceInput") && card){
      $("ioSentenceInput").value = plain;
    }
    setEditingSentence(!plain.trim(), false);
    markIODirty();
    renderSentenceTabs();
    renderTaggerStage(true);
  });
}

function tokenRoleAt(tok, headSpan, tailSpan){
  if(headSpan && tok.start >= headSpan.start && tok.end <= headSpan.end) return "H";
  if(tailSpan && tok.start >= tailSpan.start && tok.end <= tailSpan.end) return "T";
  return null;
}

function drawIOArc(animate = false){
  const svg = $("ioArcSvg"), stage = $("ioTaggerStage");
  if(!svg || !stage) return;
  const heads = [...stage.querySelectorAll(".io-tok.is-head")];
  const tails = [...stage.querySelectorAll(".io-tok.is-tail")];
  if(!heads.length || !tails.length){
    svg.innerHTML = "";
    return;
  }
  const sr = stage.getBoundingClientRect();
  if(!sr.width || !sr.height) return;
  const scrollY = stage.scrollTop || 0;
  const unionBox = els => {
    const rects = els.map(el => el.getBoundingClientRect());
    const minTop = Math.min(...rects.map(r => r.top));
    const firstRow = rects.filter(r => r.top - minTop < 10);
    const left = Math.min(...firstRow.map(r => r.left)) - sr.left;
    const right = Math.max(...firstRow.map(r => r.right)) - sr.left;
    return {cx: (left + right) / 2, top: minTop - sr.top + scrollY};
  };
  const h = unionBox(heads), t = unionBox(tails);
  const hx = h.cx, hy = h.top - 18;
  const tx = t.cx, ty = t.top - 18;
  const dist = Math.hypot(tx - hx, ty - hy);
  const multiLine = Math.abs(ty - hy) > 22;
  const lift = Math.min(42, Math.max(24, dist * 0.11)) + (multiLine ? 18 : 0);
  const cx = (hx + tx) / 2;
  const cy = Math.max(8, Math.min(hy, ty) - lift);

  const d = `M${hx.toFixed(1)} ${hy.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${tx.toFixed(1)} ${ty.toFixed(1)}`;
  const endDx = tx - cx, endDy = ty - cy, endLen = Math.max(1, Math.hypot(endDx, endDy));
  const ux = endDx / endLen, uy = endDy / endLen;
  const ax1 = tx - 7 * ux + 3.5 * uy, ay1 = ty - 7 * uy - 3.5 * ux;
  const ax2 = tx - 7 * ux - 3.5 * uy, ay2 = ty - 7 * uy + 3.5 * ux;

  // Midpoint of quadratic Bezier at t=0.5, lifted cleanly above HEAD/TAIL corner pills
  const mx = 0.25 * hx + 0.5 * cx + 0.25 * tx;
  const my = Math.max(13, Math.min(Math.min(hy, ty) - 16, 0.25 * hy + 0.5 * cy + 0.25 * ty));

  // Check if current card has a synced prediction label
  const card = activeCard();
  let label = "?", hasPred = false;
  if(!ioState.dirty && card && state.bundle){
    const tr = trace();
    const evIdx = tr.evidence.findIndex(e => e.id === card.id);
    if(evIdx >= 0){
      const eff = effectiveScoring(tr, evIdx);
      label = nice(eff.relation);
      hasPred = true;
    }
  }
  const pillW = Math.min(240, Math.max(32, textWidth(label, 12.5, "Inter") + 26));
  const approxLen = Math.round(dist + lift * 1.3);
  const pulse = (!state.reduced && hasPred)
    ? `<circle r="2.6" fill="var(--signal-positive)"><animateMotion dur="2.1s" repeatCount="indefinite" path="${d}"/></circle>`
    : "";

  const svgH = Math.max(stage.clientHeight || 0, Math.round(sr.height - 2));
  svg.setAttribute("viewBox", `0 0 ${sr.width} ${svgH}`);
  svg.style.height = "";
  svg.innerHTML = `<defs>
      <linearGradient id="ioArcGrad" x1="${hx}" y1="${hy}" x2="${tx}" y2="${ty}" gradientUnits="userSpaceOnUse">
        <stop offset="0%" stop-color="var(--head)"/>
        <stop offset="100%" stop-color="var(--tail)"/>
      </linearGradient>
    </defs>
    <path d="${d}" stroke="url(#ioArcGrad)" class="io-arc-path ${animate && !state.reduced ? "animate" : ""}" style="--arc-len:${approxLen}"/>
    <path d="M${ax1.toFixed(1)} ${ay1.toFixed(1)} L${tx.toFixed(1)} ${ty.toFixed(1)} L${ax2.toFixed(1)} ${ay2.toFixed(1)}" fill="none" stroke="var(--tail)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
    ${pulse}
    <g transform="translate(${mx.toFixed(1)} ${Math.max(12, my).toFixed(1)})">
      <rect x="${(-pillW / 2).toFixed(1)}" y="-11" width="${pillW.toFixed(1)}" height="22" rx="11" class="io-arc-pill-bg ${hasPred ? "ready" : ""}"/>
      <text x="0" y="0" class="io-arc-pill-txt">${esc(short(label, 28))}</text>
    </g>`;
}

function syncGoldSelect(){
  const sel = $("ioGoldSelect");
  const card = activeCard();
  if(!sel || !card) return;
  const gold = card.gold || "";
  const candOpts = ioState.schemas.map(s => s.relation);
  if(gold && gold !== "__none__" && !candOpts.includes(gold)) candOpts.push(gold);
  sel.innerHTML = [
    `<option value="">— Chưa gán —</option>`,
    ...candOpts.map(rel => `<option value="${esc(rel)}" ${gold === rel ? "selected" : ""}>${esc(nice(rel))}</option>`),
    `<option value="__none__" ${gold === "__none__" ? "selected" : ""}>∅ Không có quan hệ (OOD)</option>`,
  ].join("");
  sel.onchange = () => {
    const val = sel.value || null;
    card.gold = val;
    if(!ioState.dirty && state.config?.cards && state.bundle){
      const cfgCard = state.config.cards.find(c => c.id === card.id);
      if(cfgCard) cfgCard.gold = val;
      ["global", "baseline"].forEach(k => {
        const tr = state.bundle[k];
        const ei = tr?.evidence?.findIndex(e => e.id === card.id);
        if(tr && ei >= 0){
          tr.metadata = tr.metadata || {};
          tr.metadata.golds = tr.evidence.map((ev, idx) => idx === ei ? val : (goldForEvidence(tr, idx) || null));
        }
      });
    }
    renderIOOutput();
    renderIOFooter();
    const {plain: p2, headSpan: hs2, tailSpan: ts2} = parseMarkedToSpans(card.marked);
    renderSpanSummary(p2, hs2, ts2);
    if(state.view === "pipeline"){
      renderInspector();
      renderScene(false);
    }
  };
}

function renderSpanSummary(plain, headSpan, tailSpan){
  syncGoldSelect();
  const el = $("ioSpanSummary");
  const prevEl = $("ioTriplePreview");
  const hTxt = headSpan ? plain.slice(headSpan.start, headSpan.end).trim() : "";
  const tTxt = tailSpan ? plain.slice(tailSpan.start, tailSpan.end).trim() : "";
  const card = activeCard();

  if(prevEl){
    if(hTxt && tTxt && card){
      let predRel = null, predRaw = null, isWrong = false;
      if(!ioState.dirty && state.bundle){
        const tr = trace();
        const ei = tr.evidence.findIndex(e => e.id === card.id);
        if(ei >= 0){
          const eff = effectiveScoring(tr, ei);
          predRel = nice(eff.relation);
          predRaw = FRIENDLY[eff.relation] ? eff.relation : null;
          isWrong = diagnoseEvidence(tr, ei).status === "wrong";
        }
      }
      prevEl.hidden = false;
      prevEl.innerHTML = `<span class="io-tp-ent head">${esc(hTxt)}</span>
        <span class="io-tp-arrow" aria-hidden="true">→</span>
        ${predRel
          ? `<button type="button" class="io-tp-rel ${isWrong ? "is-wrong" : ""}" data-open-output-quick title="Mở bảng Kết quả dự đoán">${esc(predRel)}${predRaw ? ` <small class="mono">(${esc(predRaw)})</small>` : ""}</button>`
          : `<span class="io-tp-rel pending">${ioState.dirty ? "Chưa chạy" : "?"}</span>`}
        <span class="io-tp-arrow" aria-hidden="true">→</span>
        <span class="io-tp-ent tail">${esc(tTxt)}</span>`;
      const qBtn = prevEl.querySelector("[data-open-output-quick]");
      if(qBtn) qBtn.onclick = () => openOutputDialog("cards");
    }else{
      prevEl.hidden = true;
      prevEl.innerHTML = "";
    }
  }

  if(!el) return;
  if(!plain.trim() || (hTxt && tTxt)){
    el.hidden = true;
    el.innerHTML = "";
    return;
  }
  const missing = !hTxt && !tTxt ? "HEAD và TAIL" : (!hTxt ? "HEAD" : "TAIL");
  el.hidden = false;
  el.innerHTML = `<span class="io-span-hint">Chưa chọn đủ thực thể — bấm hoặc kéo qua từ trên câu để đánh dấu <strong>${missing}</strong>.</span>`;
}

function renderTaggerStage(animateArc = false){
  const wrap = $("ioTokenWrap"), stage = $("ioTaggerStage");
  const card = activeCard();
  if(!wrap || !stage || !card) return;
  const {plain, headSpan, tailSpan} = parseMarkedToSpans(card.marked);
  const tokens = tokenizePlain(plain);

  if(!tokens.length){
    wrap.innerHTML = `<span class="muted" style="font-size:12px">Nhập câu tiếng Anh ở ô trên rồi bấm từ để đánh dấu HEAD và TAIL…</span>`;
    $("ioArcSvg").innerHTML = "";
    renderSpanSummary(plain, null, null);
    return;
  }

  const roles = tokens.map(t => tokenRoleAt(t, headSpan, tailSpan));
  const just = ioState.justTaggedRange;
  ioState.justTaggedRange = null;

  wrap.innerHTML = tokens.map((tok, i) => {
    const role = roles[i];
    const isStart = role && roles[i - 1] !== role;
    const isEnd = role && roles[i + 1] !== role;
    const pop = just && tok.start >= just.start && tok.end <= just.end ? "just-tagged" : "";
    const cls = ["io-tok", role === "H" ? "is-head" : role === "T" ? "is-tail" : "", isStart ? "span-start" : "", isEnd ? "span-end" : "", pop].filter(Boolean).join(" ");
    return `<span class="io-tok-chunk">${tok.lead ? `<span class="io-punct">${esc(tok.lead)}</span>` : ""}<button type="button" class="${cls}" data-tok-idx="${i}" title="Bấm hoặc kéo để đánh dấu ${ioState.brush === "H" ? "HEAD" : "TAIL"}">${esc(tok.text)}</button>${tok.trail ? `<span class="io-punct">${esc(tok.trail)}</span>` : ""}</span>`;
  }).join("");

  renderSpanSummary(plain, headSpan, tailSpan);
  requestAnimationFrame(() => drawIOArc(animateArc));

  wrap.querySelectorAll("[data-tok-idx]").forEach(btn => {
    btn.addEventListener("pointerdown", ev => {
      if(ev.button !== 0) return;
      ev.preventDefault();
      const idx = Number(btn.dataset.tokIdx);
      ioState.drag = {startIdx: idx, currentIdx: idx};
      stage.setPointerCapture(ev.pointerId);
      paintDragPreview();
    });
  });
}

function paintDragPreview(){
  const wrap = $("ioTokenWrap");
  if(!wrap || !ioState.drag) return;
  const lo = Math.min(ioState.drag.startIdx, ioState.drag.currentIdx);
  const hi = Math.max(ioState.drag.startIdx, ioState.drag.currentIdx);
  wrap.querySelectorAll("[data-tok-idx]").forEach(el => {
    const idx = Number(el.dataset.tokIdx);
    const inRange = idx >= lo && idx <= hi;
    el.classList.toggle("is-preview", inRange);
    el.classList.toggle("prev-H", inRange && ioState.brush === "H");
    el.classList.toggle("prev-T", inRange && ioState.brush === "T");
  });
}

function applyTokenRange(startIdx, endIdx){
  const card = activeCard();
  if(!card) return;
  const parsed = parseMarkedToSpans(card.marked);
  const plain = parsed.plain;
  let {headSpan, tailSpan} = parsed;
  const tokens = tokenizePlain(plain);
  if(!tokens.length) return;

  const lo = Math.max(0, Math.min(startIdx, endIdx));
  const hi = Math.min(tokens.length - 1, Math.max(startIdx, endIdx));
  const brush = ioState.brush;
  const cur = brush === "H" ? headSpan : tailSpan;
  let nextSpan;

  if(lo === hi){
    const tok = tokens[lo];
    if(cur && cur.start === tok.start && cur.end === tok.end){
      nextSpan = null;
    }else if(cur && lo > 0 && cur.end === tokens[lo - 1].end){
      nextSpan = {start: cur.start, end: tok.end};
    }else if(cur && lo + 1 < tokens.length && cur.start === tokens[lo + 1].start){
      nextSpan = {start: tok.start, end: cur.end};
    }else{
      nextSpan = {start: tok.start, end: tok.end};
    }
  }else{
    nextSpan = {start: tokens[lo].start, end: tokens[hi].end};
  }

  if(brush === "H"){
    headSpan = nextSpan;
    if(spansOverlap(headSpan, tailSpan)) tailSpan = null;
  }else{
    tailSpan = nextSpan;
    if(spansOverlap(tailSpan, headSpan)) headSpan = null;
  }

  ioState.justTaggedRange = nextSpan;
  card.marked = buildMarkedFromSpans(plain, headSpan, tailSpan);
  markIODirty();
  renderTaggerStage(true);
}

function handleSentenceTextInput(){
  const card = activeCard(), ta = $("ioSentenceInput");
  if(!card || !ta) return;
  const val = ta.value;
  const prev = parseMarkedToSpans(card.marked);
  if(/\[H\][\s\S]*\[\/H\]/.test(val) && /\[T\][\s\S]*\[\/T\]/.test(val)){
    const check = validateMarkedClient(val);
    if(check.ok){
      const parsed = parseMarkedToSpans(check.text);
      if(parsed.plain.trim() !== prev.plain.trim()) card.gold = null;
      card.marked = check.text;
      ta.value = parsed.plain;
      markIODirty();
      renderTaggerStage(true);
      return;
    }
  }
  if(val.trim() !== prev.plain.trim()) card.gold = null;
  const prevH = prev.headSpan ? prev.plain.slice(prev.headSpan.start, prev.headSpan.end).trim() : "";
  const prevT = prev.tailSpan ? prev.plain.slice(prev.tailSpan.start, prev.tailSpan.end).trim() : "";
  let headSpan = null, tailSpan = null;
  if(prevH){
    const i = val.indexOf(prevH);
    if(i >= 0) headSpan = {start: i, end: i + prevH.length};
  }
  if(prevT){
    const i = val.indexOf(prevT);
    if(i >= 0){
      const cand = {start: i, end: i + prevT.length};
      if(!spansOverlap(cand, headSpan)) tailSpan = cand;
    }
  }
  card.marked = buildMarkedFromSpans(val, headSpan, tailSpan);
  markIODirty();
  renderTaggerStage(false);
}

function renderAlchemyBar(){
  const tcBtn = $("ioTypeConstraintsBtn"), dualBtn = $("ioDualityBtn"), dualLbl = $("ioDualityLabel"), prevEl = $("ioAlchemyPreview");
  if(tcBtn){
    tcBtn.classList.toggle("on", ioState.useTypeConstraints);
    tcBtn.setAttribute("aria-checked", String(ioState.useTypeConstraints));
    tcBtn.disabled = !!state.pending;
  }
  if(dualBtn){
    dualBtn.classList.toggle("on", ioState.useDuality);
    dualBtn.setAttribute("aria-checked", String(ioState.useDuality));
  }
  if(dualLbl){
    dualLbl.textContent = ioState.useDuality ? "Đối ngẫu s⁺−s⁻" : "Chỉ nhánh s⁺";
  }
  if(prevEl){
    if(ioState.useTypeConstraints){
      prevEl.hidden = true;
      prevEl.innerHTML = "";
    }else{
      const typed = ioState.schemas.find(s => /\([^)]+\)/.test(s.positive_template || ""));
      prevEl.hidden = false;
      if(typed){
        const parts = typed.positive_template.split(/(\([^)]+\))/g);
        const diffHTML = parts.map(part => /^\([^)]+\)$/.test(part)
          ? `<del class="io-stripped-type">${esc(part)}</del>`
          : esc(part)).join("");
        prevEl.innerHTML = `<span class="mono" style="opacity:.75">${esc(typed.relation)}:</span> ${diffHTML}`;
      }else{
        prevEl.innerHTML = `<span class="muted">Các quan hệ hiện tại không có cụm định kiểu <code>(...)</code> để lược bỏ.</span>`;
      }
    }
  }
}

function renderIORelations(){
  const chipsEl = $("ioSelectedSchemas"), pickerEl = $("ioSchemaPicker"), countEl = $("ioRelCount");
  const drawer = $("ioSchemaDrawer"), toggleBtn = $("ioTogglePickerBtn"), quickEl = $("ioQuickCreate");
  const poolEl = $("ioPoolStatus");
  if(!chipsEl || !pickerEl) return;

  const {set: seen, isRef} = seenTrainInfo();
  const seenInSelected = ioState.schemas.filter(s => seen.has(s.relation)).length;
  countEl.textContent = `${ioState.schemas.length}/15`;
  if(poolEl){
    if(ioState.schemas.length === 0){
      poolEl.className = "io-pool-status empty";
      poolEl.textContent = "Chưa chọn";
      poolEl.title = "Hãy chọn ít nhất 2 quan hệ ở danh sách bên phải để suy luận";
    }else if(seenInSelected === 0){
      poolEl.className = "io-pool-status zs";
      poolEl.textContent = "Zero-shot · Chưa học";
      poolEl.title = isRef
        ? "Toàn bộ nhãn dự đoán nằm trong kho chưa học (theo phân tách tham chiếu FewRel)"
        : "Toàn bộ nhãn dự đoán chưa xuất hiện trong tập train của checkpoint";
    }else{
      poolEl.className = "io-pool-status seen";
      poolEl.textContent = `Có ${seenInSelected} nhãn đã học`;
      poolEl.title = isRef
        ? "Có nhãn thuộc tập train tham chiếu"
        : "Có nhãn xuất hiện trong tập train của checkpoint";
    }
  }
  if($("ioClearRelsBtn")){
    $("ioClearRelsBtn").hidden = ioState.schemas.length === 0;
  }

  syncGoldSelect();
  renderAlchemyBar();
  const desktopSplit = isDesktopRelationSplit();
  const pickerVisible = desktopSplit || ioState.pickerOpen;
  if(drawer) drawer.hidden = !pickerVisible;
  if(toggleBtn){
    toggleBtn.hidden = desktopSplit;
    toggleBtn.textContent = ioState.pickerOpen ? "Đóng" : "＋ Thêm";
    toggleBtn.setAttribute("aria-expanded", String(ioState.pickerOpen));
  }

  chipsEl.innerHTML = ioState.schemas.length
    ? ioState.schemas.map(s => {
        const kind = schemaTagKind(s.relation);
        const label = FRIENDLY[s.relation] || s.relation;
        const rawTag = FRIENDLY[s.relation] ? `<small class="io-chip-raw mono">(${esc(s.relation)})</small>` : "";
        const tagTitle = kind === "zs"
          ? (isRef ? "Kho chưa học (Zero-shot tham chiếu)" : "Kho chưa học (Zero-shot)")
          : (isRef ? "Kho đã học (Train FewRel tham chiếu)" : "Kho đã học (Train)");
        return `<span class="io-chip ${kind}" title="${esc(s.relation + "\n" + s.positive_template + "\n" + tagTitle)}">
          <span class="io-dot ${kind}"></span>
          <span class="io-chip-txt">${esc(label)}${rawTag}</span>
          <button type="button" data-io-remove-rel="${esc(s.relation)}" aria-label="Bỏ ${esc(s.relation)}">×</button>
        </span>`;
      }).join("")
    : `<span class="io-empty-rels">Chưa chọn quan hệ nào — tích chọn trong danh sách bên phải hoặc nhập tên mới để thêm.</span>`;

  chipsEl.querySelectorAll("[data-io-remove-rel]").forEach(btn => btn.onclick = () => {
    ioState.schemas = ioState.schemas.filter(s => s.relation !== btn.dataset.ioRemoveRel);
    markIODirty();
    renderIORelations();
  });

  if(!pickerVisible) return;

  const selectedSet = new Set(ioState.schemas.map(s => s.relation));
  const rawQuery = ($("ioSchemaSearch")?.value || "").trim();
  const query = rawQuery.toLowerCase();
  const all = ioAllSchemas();
  const exactExists = all.some(s => s.relation.toLowerCase() === query);

  const unseenList = all.filter(s => !seen.has(s.relation));
  const seenList = all.filter(s => seen.has(s.relation));
  const tab = ioState.repoTab || "all";

  $("ioRepoAllBtn")?.classList.toggle("active", tab === "all");
  $("ioRepoUnseenBtn")?.classList.toggle("active", tab === "unseen");
  $("ioRepoSeenBtn")?.classList.toggle("active", tab === "seen");
  $("ioRepoAllBtn")?.setAttribute("aria-selected", String(tab === "all"));
  $("ioRepoUnseenBtn")?.setAttribute("aria-selected", String(tab === "unseen"));
  $("ioRepoSeenBtn")?.setAttribute("aria-selected", String(tab === "seen"));
  if($("ioRepoAllCount")) $("ioRepoAllCount").textContent = String(all.length);
  if($("ioRepoUnseenCount")) $("ioRepoUnseenCount").textContent = String(unseenList.length);
  if($("ioRepoSeenCount")) $("ioRepoSeenCount").textContent = String(seenList.length);

  if(quickEl){
    if(rawQuery && !/[[\]]/.test(rawQuery) && !exactExists){
      quickEl.hidden = false;
      quickEl.innerHTML = `<div class="io-quick-row">
          <span style="font-size:11px">Thêm vào kho chưa học: <strong class="mono">${esc(rawQuery)}</strong></span>
          <button type="button" id="ioQuickCreateBtn" class="io-quick-btn">+ Tạo mới</button>
        </div>
        <details class="io-quick-tpl">
          <summary>Tùy chỉnh mẫu [HEAD] / [TAIL]</summary>
          <div class="io-quick-tpl-fields">
            <input id="ioCustomPos" placeholder="Khẳng định: [HEAD] has the relation ${esc(rawQuery)} with [TAIL] .">
            <input id="ioCustomNeg" placeholder="Phủ định: [HEAD] does not have the relation ${esc(rawQuery)} with [TAIL] .">
          </div>
        </details>`;
      $("ioQuickCreateBtn").onclick = () => addCustomSchema(rawQuery);
    }else{
      quickEl.hidden = true;
      quickEl.innerHTML = "";
    }
  }

  const matchesQuery = s => {
    if(!query) return true;
    const friendly = (FRIENDLY[s.relation] || "").toLowerCase();
    return s.relation.toLowerCase().includes(query) || friendly.includes(query);
  };
  const sortSelectedFirst = list => [...list].sort((a, b) => Number(selectedSet.has(b.relation)) - Number(selectedSet.has(a.relation)));
  const renderRows = (list, kind) => sortSelectedFirst(list.filter(matchesQuery)).slice(0, 80).map(s => {
    const isSel = selectedSet.has(s.relation);
    const friendly = FRIENDLY[s.relation];
    const primary = friendly || s.relation;
    const secondary = friendly ? `<small class="io-opt-raw mono">${esc(s.relation)}</small>` : "";
    const tagText = kind === "zs" ? "Chưa học" : "Đã học";
    return `<button type="button" class="io-schema-opt ${isSel ? "selected" : ""}" data-io-toggle-rel="${esc(s.relation)}" role="checkbox" aria-checked="${isSel}" title="${esc(s.relation + "\n" + s.positive_template)}">
      <span class="io-opt-check" aria-hidden="true">${isSel ? "✓" : ""}</span>
      <span class="io-opt-left"><span class="io-dot ${kind}"></span><span class="io-opt-txt">${esc(primary)}</span>${secondary}</span>
      <span class="io-opt-tag ${kind}">${tagText}</span>
    </button>`;
  }).join("");

  let listHTML = "";
  if(tab === "all"){
    const uRows = renderRows(unseenList, "zs");
    const sRows = renderRows(seenList, "seen");
    if(uRows) listHTML += `<div class="io-picker-group-head zs"><span class="io-dot zs"></span>Quan hệ chưa học · Zero-shot</div>${uRows}`;
    if(sRows) listHTML += `<div class="io-picker-group-head seen"><span class="io-dot seen"></span>Quan hệ đã học · Train</div>${sRows}`;
  }else if(tab === "unseen"){
    listHTML = renderRows(unseenList, "zs");
  }else{
    listHTML = renderRows(seenList, "seen");
  }

  pickerEl.innerHTML = listHTML || `<div class="muted" style="padding:12px;font-size:11.5px;text-align:center">Không tìm thấy quan hệ phù hợp.</div>`;

  pickerEl.querySelectorAll("[data-io-toggle-rel]").forEach(btn => btn.onclick = () => {
    const rel = btn.dataset.ioToggleRel;
    if(selectedSet.has(rel)){
      ioState.schemas = ioState.schemas.filter(s => s.relation !== rel);
    }else{
      if(ioState.schemas.length >= 15){
        notify("Tối đa 15 quan hệ dự đoán.", true);
        return;
      }
      const found = ioAllSchemas().find(s => s.relation === rel);
      if(!found) return;
      ioState.schemas.push(clone(found));
    }
    markIODirty();
    renderIORelations();
  });
}

function addCustomSchema(rel){
  const name = String(rel || "").trim();
  if(!name || /[[\]]/.test(name)){
    notify("Tên quan hệ không hợp lệ (không chứa [ hoặc ]).", true);
    return;
  }
  if(ioState.schemas.some(s => s.relation.toLowerCase() === name.toLowerCase())){
    notify(`Quan hệ "${name}" đã có trong danh sách ứng viên.`, true);
    return;
  }
  if(ioState.schemas.length >= 15){
    notify("Đã đạt tối đa 15 quan hệ ứng viên; hãy bỏ bớt trước khi thêm.", true);
    return;
  }
  let pos = ($("ioCustomPos")?.value || "").trim();
  let neg = ($("ioCustomNeg")?.value || "").trim();
  if(!pos) pos = `[HEAD] has the relation ${name} with [TAIL] .`;
  if(!neg) neg = `[HEAD] does not have the relation ${name} with [TAIL] .`;
  for(const tpl of [pos, neg]){
    if(tpl.split("[HEAD]").length - 1 !== 1 || tpl.split("[TAIL]").length - 1 !== 1){
      notify("Mỗi mẫu khẳng định/phủ định phải có đúng một [HEAD] và một [TAIL].", true);
      return;
    }
    if(/[[\]]/.test(tpl.replace("[HEAD]", "").replace("[TAIL]", ""))){
      notify("Mẫu không được chứa marker ngoài [HEAD] và [TAIL].", true);
      return;
    }
  }
  ioState.schemas.push({relation: name, positive_template: pos, negative_template: neg});
  if($("ioSchemaSearch")) $("ioSchemaSearch").value = "";
  ioState.pickerOpen = false;
  markIODirty();
  renderIORelations();
  notify(`Đã thêm quan hệ Zero-shot "${name}".`);
}

function renderIOFooter(){
  const statusEl = $("ioDirtyStatus"), runBtn = $("ioRunBtn"), liveBtn = $("ioLiveDemoBtn"), bar = $("ioLoadingBar");
  const summaryEl = $("ioDockSummary"), badgeEl = $("ioOutputBadge"), outBtn = $("ioOpenOutputBtn");
  if(!statusEl || !runBtn) return;

  const activeCount = ioState.cards.filter(c => c.active).length;
  const scopeLabel = state.mode === "global" ? "Cả hồ sơ" : "Từng câu";
  if(summaryEl){
    summaryEl.innerHTML = `<strong>${activeCount}</strong> câu đang bật · <strong>${ioState.schemas.length}</strong> quan hệ · <span>${scopeLabel}</span>`;
  }

  if(badgeEl && state.bundle){
    const t = trace();
    if(ioState.dirty){
      badgeEl.textContent = "Bản trước";
      badgeEl.className = "io-output-badge mono";
    }else{
      const diags = t.evidence.map((_, ei) => diagnoseEvidence(t, ei));
      const withGold = diags.filter(d => !!d.gold);
      const wrongCnt = diags.filter(d => d.status === "wrong").length;
      if(withGold.length){
        badgeEl.textContent = wrongCnt ? `✗ ${wrongCnt} lỗi` : `✓ ${withGold.length}/${withGold.length}`;
        badgeEl.className = `io-output-badge mono ${wrongCnt ? "err" : "ok"}`;
      }else{
        badgeEl.textContent = `${t.evidence.length} thẻ`;
        badgeEl.className = "io-output-badge mono ok";
      }
    }
  }

  if(bar) bar.classList.toggle("active", !!state.pending);
  if(state.pending){
    statusEl.hidden = false;
    statusEl.className = "io-dirty-status";
    statusEl.textContent = "Đang suy luận…";
    runBtn.disabled = true;
    runBtn.textContent = "Đang chạy…";
    if(liveBtn) liveBtn.disabled = true;
    if(outBtn) outBtn.disabled = true;
    return;
  }
  runBtn.disabled = false;
  runBtn.textContent = "▶ Chạy suy luận";
  if(liveBtn) liveBtn.disabled = false;
  if(outBtn) outBtn.disabled = false;
  if(ioState.dirty){
    statusEl.hidden = false;
    statusEl.className = "io-dirty-status dirty";
    statusEl.textContent = "Có thay đổi chưa chạy";
  }else{
    statusEl.hidden = false;
    statusEl.className = "io-dirty-status synced";
    statusEl.textContent = "Đã đồng bộ";
  }
}

function ioSignedBar(value, max){
  const color = value >= 0 ? "var(--signal-positive)" : "var(--signal-negative)";
  const amount = Math.abs(value) / Math.max(0.0001, max) * 50;
  return `<div class="signed-quantity"><span class="zero-axis"></span><span class="quantity-fill ${value < 0 ? "to-left" : "to-right"}" style="--bar-color:${color};width:${amount.toFixed(2)}%"></span></div>`;
}

function startLivePipeline(propIndex, autoplay = true, targetStep = null, xrayMode = null){
  closeOutputDialog();
  state.selected = Math.max(0, propIndex);
  state.sourceRank = 0;
  setView("pipeline");
  if(targetStep !== null){
    if(targetStep === 5 && xrayMode){
      state.matrix = true;
      state.linkView = "matrix";
      state.matrixSort = xrayMode;
    }else if(targetStep !== 5){
      state.matrix = false;
    }
    goStep(targetStep);
    renderInspector();
    return;
  }
  setTime(autoplay && !state.reduced ? 0 : (STEPS.length - 1) * STEP_SECONDS + (state.reduced ? STEP_SECONDS - .001 : 0));
  if(autoplay){
    state.stopAt = null;
    state.playing = !state.reduced;
  }else{
    finishScene();
  }
  renderScene(false);
  renderInspector();
  renderPlayer();
}

function goldForEvidence(t, ei){
  const ev = t?.evidence?.[ei];
  if(!ev) return null;
  const ioC = ioState.cards.find(c => c.id === ev.id);
  if(ioC) return ioC.gold || null;
  const cfgC = state.config?.cards?.find(c => c.id === ev.id);
  if(cfgC) return cfgC.gold || null;
  const metaG = t?.metadata?.golds?.[ei];
  return metaG || null;
}

function diagnoseEvidence(t, ei){
  const eff = effectiveScoring(t, ei);
  const gold = goldForEvidence(t, ei);
  const pred = eff.relation;
  const isKnown = !!gold;
  const isWrong = isKnown && (gold === "__none__" || gold !== pred);
  const goldRi = gold && gold !== "__none__" ? t.relations.indexOf(gold) : -1;
  const goldScore = goldRi >= 0 ? Number((ioState.useDuality ? t.scores[ei][goldRi] : t.positive_logits[ei][goldRi]) ?? 0) : null;
  const propIdx = ei * t.relations.length + eff.bestRi;
  const gateVal = t.gates?.[propIdx] ?? null;

  if(gold === "__none__"){
    return {
      status: "wrong",
      gold,
      goldRi,
      goldScore,
      eff,
      headline: "Ép chọn trong thế giới đóng (Không có No-Relation)",
      reason: `Câu không thuộc quan hệ nào trong tập ứng viên${eff.margin < 0 ? ` (mọi ứng viên đều bị bác bỏ sâu, cao nhất = ${fmt(eff.margin)} < 0)` : ""}, nhưng argmax vẫn cưỡng bức gán "${nice(pred)}".`,
      jumps: [
        {label: "Bước 09: Điểm âm 2 nhánh ▶", step: 8, propIdx},
        {label: "Bước 10: Ép chọn argmax ▶", step: 9, propIdx},
      ],
    };
  }
  if(isWrong && eff.margin < 0){
    return {
      status: "wrong",
      gold,
      goldRi,
      goldScore,
      eff,
      headline: `Bác bỏ toàn bộ ứng viên (${fmt(eff.margin)} < 0) · Chọn nhãn "ít âm nhất"`,
      reason: `Nhãn chuẩn "${nice(gold)}" bị bác bỏ sâu (${goldScore !== null ? fmt(goldScore) : "ngoài tập chọn"}), còn "${nice(pred)}" cũng mang điểm âm (${fmt(eff.margin)}) nhưng thắng do ít âm hơn — điển hình khi gặp phủ định, lối diễn đạt gián tiếp hoặc lệch kiểu thực thể.`,
      jumps: [
        {label: "Bước 04: 6 vị trí biên ▶", step: 3, propIdx},
        {label: "Bước 10: Ép chọn argmax ▶", step: 9, propIdx},
      ],
    };
  }
  if(isWrong && goldScore !== null && goldScore > 1.5 && eff.margin > 1.5){
    return {
      status: "wrong",
      gold,
      goldRi,
      goldScore,
      eff,
      headline: eff.gap < 1.2
        ? `Nhầm quan hệ đồng kiểu · Ranh giới siêu hẹp (Gap = ${fmt(eff.gap)})`
        : `Đồng thuận ± giả đa nhãn (+${fmt(eff.margin)} vs +${fmt(goldScore)})`,
      reason: `Cả "${nice(pred)}" (+${fmt(eff.margin)}) và nhãn chuẩn "${nice(gold)}" (+${fmt(goldScore)}) đều bật tín hiệu dương. EntityRep chỉ đọc 6 token biên nên khó tách sắc thái vị từ đồng kiểu/ngược chiều; đồng thời thiếu loại trừ nội câu làm vùng cấm T* → F* trên Ma trận X-Ray bị phá vỡ.`,
      jumps: [
        {label: "Bước 04: 6 token biên ▶", step: 3, propIdx},
        {label: "Bước 06: Sụp đổ X-Ray ▶", step: 5, propIdx, xrayMode: "gold"},
      ],
    };
  }
  if(isWrong){
    return {
      status: "wrong",
      gold,
      goldRi,
      goldScore,
      eff,
      headline: `Nhiễu ngữ cảnh phụ lấn át nhãn chuẩn "${nice(gold)}"`,
      reason: `Nhãn chuẩn "${nice(gold)}" bị đẩy xuống ${goldScore !== null ? fmt(goldScore) : "ngoài tập chọn"} trong khi "${nice(pred)}" đạt ${fmt(eff.margin)}. Từ khóa phụ trong câu hút Cross-Attention tại [HEAD]/[TAIL]${gateVal !== null && gateVal > 0.99 ? `, và Gate bão hòa (λ = ${fmt(gateVal)}) chặn thông tin toàn cục cứu lỗi này` : ""}.`,
      jumps: [
        {label: "Bước 03: Token ngữ cảnh ▶", step: 2, propIdx},
        {label: "Bước 06: X-Ray T*/F* ▶", step: 5, propIdx, xrayMode: "gold"},
        {label: "Bước 08: Gate λ≈1 ▶", step: 7, propIdx},
      ],
    };
  }
  if(eff.margin < 0){
    return {
      status: "warn",
      matched: isKnown && !isWrong,
      gold,
      goldRi,
      goldScore,
      eff,
      headline: `Cảnh báo: Điểm thắng âm (${fmt(eff.margin)} < 0)`,
      reason: `Mô hình bác bỏ cả ứng viên dẫn đầu (s⁺ < s⁻), chỉ chọn do không có ngưỡng từ chối No-Relation.`,
      jumps: [{label: "Bước 09: Chấm điểm ± ▶", step: 8, propIdx}],
    };
  }
  if(eff.dualStatus.key === "conflict"){
    return {
      status: "warn",
      matched: isKnown && !isWrong,
      gold,
      goldRi,
      goldScore,
      eff,
      headline: `Cảnh báo: Xung đột hai nhánh ± (${eff.dualStatus.label})`,
      reason: `Từ khóa gây nhiễu làm cả s⁺ và s⁻ mang cùng dấu — dự đoán mong manh, dễ đổi nhãn khi tăng số lượng ứng viên m.`,
      jumps: [
        {label: "Bước 05: Sign ± ▶", step: 4, propIdx},
        {label: "Bước 09: Chấm điểm ▶", step: 8, propIdx},
      ],
    };
  }
  return {
    status: isKnown ? "correct" : "neutral",
    matched: isKnown && !isWrong,
    gold,
    goldRi,
    goldScore,
    eff,
    headline: "",
    reason: "",
    jumps: [],
  };
}

function effectiveScoring(t, ei){
  const dualScores = t.scores[ei] || [0];
  const posScores = t.positive_logits[ei] || dualScores;
  const activeScores = ioState.useDuality ? dualScores : posScores;
  const order = activeScores.map((score, ri) => ({score, ri})).sort((a, b) => b.score - a.score);
  const dualOrder = dualScores.map((score, ri) => ({score, ri})).sort((a, b) => b.score - a.score);
  const bestRi = order[0].ri;
  const dualBestRi = dualOrder[0].ri;
  const margin = order[0].score;
  const gap = order.length > 1 ? order[0].score - order[1].score : order[0].score;
  const pLog = Number(t.positive_logits?.[ei]?.[bestRi] ?? 0);
  const nLog = Number(t.negative_logits?.[ei]?.[bestRi] ?? 0);
  let dualStatus;
  if((pLog > 0 && nLog > 0) || (pLog < 0 && nLog < 0)){
    dualStatus = {
      key: "conflict",
      label: "Xung đột ±",
      title: `Hai nhánh cùng dấu (${pLog >= 0 ? "+" : ""}${fmt(pLog)} / ${fmt(nLog)}) — tín hiệu khẳng định và phủ định mâu thuẫn nhau.`,
    };
  }else if(pLog > 0 && nLog < 0 && gap >= 2.0){
    dualStatus = {
      key: "agree",
      label: "Đồng thuận ±",
      title: `Nhánh khẳng định dương (+${fmt(pLog)}) và phủ định âm (${fmt(nLog)}) đồng thuận rõ.`,
    };
  }else{
    dualStatus = {
      key: "uncertain",
      label: "Mơ hồ",
      title: `Khoảng cách điểm nhỏ hoặc tín hiệu hai nhánh chưa tách bạch rõ (${pLog >= 0 ? "+" : ""}${fmt(pLog)} / ${fmt(nLog)}).`,
    };
  }
  return {
    order,
    bestRi,
    relation: t.relations[bestRi],
    margin,
    gap,
    dualBestRi,
    dualityChanged: !ioState.useDuality && bestRi !== dualBestRi,
    dualStatus,
  };
}

function winningPropIndexForCard(cardId){
  const tr = trace();
  const ei = Math.max(0, tr.evidence.findIndex(e => e.id === cardId));
  return ei * tr.relations.length + effectiveScoring(tr, ei).bestRi;
}

function renderIOKnowledgeGraph(t, other){
  const resultsEl = $("ioResults");
  const W = 960;
  const nodeMap = new Map();
  const edges = [];

  t.evidence.forEach((e, ei) => {
    const eff = effectiveScoring(t, ei);
    const otherEff = other ? effectiveScoring(other, ei) : null;
    const hKey = e.head.trim().toLowerCase();
    const tKey = e.tail.trim().toLowerCase();
    if(!nodeMap.has(hKey)) nodeMap.set(hKey, {key: hKey, label: e.head.trim(), roles: new Set(), degree: 0});
    if(!nodeMap.has(tKey)) nodeMap.set(tKey, {key: tKey, label: e.tail.trim(), roles: new Set(), degree: 0});
    const hNode = nodeMap.get(hKey), tNode = nodeMap.get(tKey);
    hNode.roles.add("H");
    tNode.roles.add("T");
    hNode.degree++;
    if(hKey !== tKey) tNode.degree++;
    edges.push({
      ei,
      evidence: e,
      srcKey: hKey,
      dstKey: tKey,
      eff,
      kind: schemaTagKind(eff.relation),
      modeDiff: otherEff && otherEff.relation !== eff.relation,
      propIndex: ei * t.relations.length + eff.bestRi,
    });
  });

  // Partition into connected components for clean overlap-free layout
  const adj = new Map([...nodeMap.keys()].map(k => [k, new Set()]));
  edges.forEach(ed => {
    adj.get(ed.srcKey).add(ed.dstKey);
    adj.get(ed.dstKey).add(ed.srcKey);
  });
  const visited = new Set();
  const components = [];
  for(const key of nodeMap.keys()){
    if(visited.has(key)) continue;
    const comp = [];
    const q = [key];
    visited.add(key);
    while(q.length){
      const cur = q.shift();
      comp.push(nodeMap.get(cur));
      for(const nb of adj.get(cur)){
        if(!visited.has(nb)){
          visited.add(nb);
          q.push(nb);
        }
      }
    }
    components.push(comp);
  }

  let curY = 44;
  const rowStep = 94;
  const compGap = 24;
  components.forEach(comp => {
    const left = [], mid = [], right = [];
    comp.forEach(n => {
      const hasH = n.roles.has("H"), hasT = n.roles.has("T");
      if(hasH && hasT) mid.push(n);
      else if(hasH) left.push(n);
      else right.push(n);
    });
    if(!left.length && !right.length && mid.length > 1){
      mid.forEach((n, i) => (i % 2 === 0 ? left : right).push(n));
      mid.length = 0;
    }
    const useThreeCols = mid.length > 0 && (left.length > 0 || right.length > 0);
    const cols = useThreeCols
      ? [{list: left, x: 145, w: 200}, {list: mid, x: 480, w: 200}, {list: right, x: 815, w: 200}]
      : [
          {list: [...left, ...mid.filter((_, i) => i % 2 === 0)], x: 185, w: 230},
          {list: [...right, ...mid.filter((_, i) => i % 2 === 1)], x: 775, w: 230},
        ];
    const maxRows = Math.max(1, ...cols.map(c => c.list.length));
    const compH = (maxRows - 1) * rowStep;
    cols.forEach(col => {
      const n = col.list.length;
      if(!n) return;
      col.list.forEach((node, idx) => {
        const y = n === 1
          ? curY + compH / 2
          : curY + idx * (compH / (n - 1));
        node.x = col.x;
        node.y = y;
        node.w = col.w;
        node.h = 44;
      });
    });
    curY += compH + rowStep * 0.55 + compGap;
  });

  const H = Math.max(280, Math.round(curY + 12));

  // Group parallel edges between the same unordered node pair to fan curves neatly
  const pairGroups = new Map();
  edges.forEach(ed => {
    const pk = ed.srcKey < ed.dstKey ? `${ed.srcKey}||${ed.dstKey}` : `${ed.dstKey}||${ed.srcKey}`;
    if(!pairGroups.has(pk)) pairGroups.set(pk, []);
    pairGroups.get(pk).push(ed);
  });

  const edgeSVG = edges.map((ed, idx) => {
    const a = nodeMap.get(ed.srcKey), b = nodeMap.get(ed.dstKey);
    const pk = ed.srcKey < ed.dstKey ? `${ed.srcKey}||${ed.dstKey}` : `${ed.dstKey}||${ed.srcKey}`;
    const siblings = pairGroups.get(pk);
    const sibIdx = siblings.indexOf(ed);
    const diag = diagnoseEvidence(t, ed.ei);
    const isWrong = diag.status === "wrong";
    const isConflict = ed.eff.dualStatus.key === "conflict";
    const strokeCol = isWrong ? "var(--signal-error)" : isConflict ? "var(--signal-negative)" : "var(--signal-positive)";
    let d, mx, my, ax1, ay1, ax2, ay2, tipX, tipY, goldArcHTML = "";

    if(ed.srcKey === ed.dstKey){
      const sx = a.x + a.w * 0.25, sy = a.y - a.h / 2;
      const ex = a.x - a.w * 0.25, ey = a.y - a.h / 2;
      d = `M${sx.toFixed(1)} ${sy.toFixed(1)} C${(sx + 24).toFixed(1)} ${(sy - 56).toFixed(1)} ${(ex - 24).toFixed(1)} ${(ey - 56).toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
      mx = a.x; my = a.y - a.h / 2 - 42;
      tipX = ex; tipY = ey;
      ax1 = ex - 5; ay1 = ey - 6; ax2 = ex + 5; ay2 = ey - 6;
    }else{
      const dx = b.x - a.x, dy = b.y - a.y, len = Math.max(1, Math.hypot(dx, dy));
      const ux = dx / len, uy = dy / len;
      const sx = a.x + ux * (a.w * 0.48), sy = a.y + uy * (a.h * 0.45);
      const ex = b.x - ux * (b.w * 0.48 + 4), ey = b.y - uy * (b.h * 0.45 + 4);
      const count = siblings.length;
      const offset = (isWrong && diag.gold && diag.gold !== "__none__" && count === 1)
        ? -24
        : (count === 1 ? (idx % 2 === 0 ? -12 : 12) : (sibIdx - (count - 1) / 2) * 54);
      const nx = -uy, ny = ux;
      const cx = (sx + ex) / 2 + nx * offset;
      const cy = (sy + ey) / 2 + ny * offset;
      d = `M${sx.toFixed(1)} ${sy.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
      const tParam = count > 1 ? 0.46 + (sibIdx % 2) * 0.08 : 0.5;
      const u1 = 1 - tParam;
      mx = u1 * u1 * sx + 2 * u1 * tParam * cx + tParam * tParam * ex;
      my = u1 * u1 * sy + 2 * u1 * tParam * cy + tParam * tParam * ey;
      const endDx = ex - cx, endDy = ey - cy, endLen = Math.max(1, Math.hypot(endDx, endDy));
      const eux = endDx / endLen, euy = endDy / endLen;
      tipX = ex; tipY = ey;
      ax1 = ex - 7 * eux + 3.5 * euy; ay1 = ey - 7 * euy - 3.5 * eux;
      ax2 = ex - 7 * eux - 3.5 * euy; ay2 = ey - 7 * euy + 3.5 * eux;

      if(isWrong && diag.gold && diag.gold !== "__none__" && count === 1){
        const gOff = 34;
        const gcx = (sx + ex) / 2 + nx * gOff, gcy = (sy + ey) / 2 + ny * gOff;
        const gd = `M${sx.toFixed(1)} ${sy.toFixed(1)} Q${gcx.toFixed(1)} ${gcy.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
        const gmx = 0.25 * sx + 0.5 * gcx + 0.25 * ex;
        const gmy = 0.25 * sy + 0.5 * gcy + 0.25 * ey;
        const gTxt = `★ Chuẩn: ${short(nice(diag.gold), 24)}`;
        const gW = Math.min(240, Math.max(96, textWidth(gTxt, 9.5, "Inter") + 18));
        goldArcHTML = `<path d="${gd}" fill="none" stroke="var(--head)" stroke-width="1.4" stroke-dasharray="4 3" opacity=".82"/>
          <g transform="translate(${gmx.toFixed(1)} ${gmy.toFixed(1)})">
            <rect x="${(-gW / 2).toFixed(1)}" y="-10" width="${gW.toFixed(1)}" height="20" rx="10" class="io-kg-gold-pill"/>
            <text x="0" y="0" class="io-kg-gold-txt">${esc(gTxt)}</text>
          </g>`;
      }
    }

    const label = short(nice(ed.eff.relation), 28);
    const pillTxt = isWrong
      ? (diag.gold === "__none__" ? `✗ ${label} (∅ OOD)` : `✗ ${label} · ${fmt(ed.eff.margin)}`)
      : `${label} · ${fmt(ed.eff.margin)}`;
    const pillW = Math.min(285, Math.max(102, textWidth(pillTxt, 10.5, "Inter") + (ed.kind === "zs" ? 26 : 18)));
    const approxLen = 520;
    const pulse = !state.reduced
      ? `<circle r="2.8" fill="${strokeCol}"><animateMotion dur="${(2.1 + (idx % 3) * 0.25).toFixed(2)}s" repeatCount="indefinite" path="${d}"/></circle>`
      : "";
    const statusDotColor = isWrong ? "var(--signal-error)" : isConflict ? "var(--signal-negative)" : ed.kind === "zs" ? "var(--signal-positive)" : ed.kind === "seen" ? "var(--signal-negative)" : "var(--muted)";

    return `<g class="io-kg-edge ${isWrong ? "is-wrong" : ""}" data-kg-ei="${ed.ei}" data-kg-prop="${ed.propIndex}" role="button" tabindex="0" aria-label="${esc(ed.evidence.id)}: ${esc(ed.evidence.head)} — ${esc(ed.eff.relation)} → ${esc(ed.evidence.tail)}">
      <title>${esc(ed.evidence.id)}: ${esc(ed.evidence.head)} → ${esc(ed.eff.relation)} → ${esc(ed.evidence.tail)} (Điểm: ${fmt(ed.eff.margin)}, Gap: ${fmt(ed.eff.gap)})${diag.gold ? ` · Chuẩn: ${diag.gold === "__none__" ? "Không có quan hệ" : diag.gold}` : ""}</title>
      ${goldArcHTML}
      <path d="${d}" stroke="${strokeCol}" class="io-kg-edge-path" style="--kg-delay:${idx * 70}ms;--kg-len:${approxLen}"/>
      <path d="M${ax1.toFixed(1)} ${ay1.toFixed(1)} L${tipX.toFixed(1)} ${tipY.toFixed(1)} L${ax2.toFixed(1)} ${ay2.toFixed(1)}" fill="none" stroke="${strokeCol}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      ${pulse}
      <g transform="translate(${mx.toFixed(1)} ${my.toFixed(1)})" class="io-kg-pill">
        <rect x="${(-pillW / 2).toFixed(1)}" y="-12" width="${pillW.toFixed(1)}" height="24" rx="12" class="io-kg-pill-bg ${isWrong ? "wrong" : ""} ${isConflict ? "conflict" : ""} ${ed.eff.dualityChanged || ed.modeDiff ? "diff" : ""}"/>
        <circle cx="${(-pillW / 2 + 11).toFixed(1)}" cy="0" r="3" fill="${statusDotColor}"/>
        <text x="${(ed.kind === "zs" || ed.kind === "seen" || isWrong ? 5 : 4).toFixed(1)}" y="0" class="io-kg-pill-txt">${esc(pillTxt)}</text>
      </g>
    </g>`;
  }).join("");

  const nodeSVG = [...nodeMap.values()].map((n, idx) => {
    const hasH = n.roles.has("H"), hasT = n.roles.has("T");
    const roleClass = hasH && hasT ? "both" : hasH ? "head" : "tail";
    const roleTag = hasH && hasT ? "H·T" : hasH ? "HEAD" : "TAIL";
    const tagCol = hasH && hasT ? "url(#ioKgBridgeGrad)" : hasH ? "var(--head)" : "var(--tail)";
    const maxChars = n.w >= 210 ? 28 : 22;
    return `<g transform="translate(${n.x.toFixed(1)} ${n.y.toFixed(1)})">
      <g class="io-kg-node ${roleClass}" style="--node-delay:${idx * 35}ms">
        <title>${esc(n.label)} (${roleTag} · ${n.degree} liên kết)</title>
        <rect x="${(-n.w / 2).toFixed(1)}" y="${(-n.h / 2).toFixed(1)}" width="${n.w}" height="${n.h}" rx="8" class="io-kg-node-box ${roleClass}"/>
        <rect x="${(-n.w / 2 + 8).toFixed(1)}" y="${(-n.h / 2 + 7).toFixed(1)}" width="30" height="12" rx="3" fill="${tagCol}" opacity=".2"/>
        <text x="${(-n.w / 2 + 23).toFixed(1)}" y="${(-n.h / 2 + 13.5).toFixed(1)}" class="io-kg-role-txt ${roleClass}">${roleTag}</text>
        ${n.degree >= 2 ? `<text x="${(n.w / 2 - 10).toFixed(1)}" y="${(-n.h / 2 + 14).toFixed(1)}" class="io-kg-deg-txt">×${n.degree}</text>` : ""}
        <text x="0" y="9" class="io-kg-node-label">${esc(short(n.label, maxChars))}</text>
      </g>
    </g>`;
  }).join("");

  const hubs = [...nodeMap.values()].filter(n => n.degree >= 2).length;
  const conflictCount = edges.filter(e => e.eff.dualStatus.key === "conflict").length;
  const wrongCount = edges.filter(e => diagnoseEvidence(t, e.ei).status === "wrong").length;

  resultsEl.innerHTML = `<div class="io-kg-card">
    <div class="io-kg-head">
      <span class="mono">${nodeMap.size} thực thể · ${edges.length} quan hệ${hubs ? ` · ${hubs} nút cầu nối` : ""}${wrongCount ? ` · <b style="color:var(--signal-error)">${wrongCount} dự đoán sai</b>` : ""}</span>
      <div class="io-kg-legend">
        <span><i class="io-dot zs"></i>Zero-shot</span>
        <span><i class="io-dot seen"></i>Đã học / Xung đột ±${conflictCount ? ` (${conflictCount})` : ""}</span>
        ${wrongCount ? `<span><i class="io-dot err"></i>Sai / ★ Chuẩn</span>` : ""}
      </div>
    </div>
    <svg id="ioKgSvg" class="io-kg-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Đồ thị tri thức từ các câu đầu vào">
      <defs>
        <linearGradient id="ioKgBridgeGrad" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="var(--head)"/>
          <stop offset="100%" stop-color="var(--tail)"/>
        </linearGradient>
      </defs>
      <g class="io-kg-edges">${edgeSVG}</g>
      <g class="io-kg-nodes">${nodeSVG}</g>
    </svg>
    <div id="ioKgCaption" class="io-kg-caption">Di chuột lên cạnh bất kỳ để đọc câu nguồn · Bấm cạnh để phát <strong>10 bước suy luận ▶</strong></div>
  </div>`;

  const kgSvg = $("ioKgSvg"), capEl = $("ioKgCaption");
  const defaultCaption = `Di chuột lên cạnh bất kỳ để đọc câu nguồn · Bấm cạnh để phát <strong>10 bước suy luận ▶</strong>`;
  resultsEl.querySelectorAll("[data-kg-ei]").forEach(el => {
    const ei = Number(el.dataset.kgEi);
    const propIdx = Number(el.dataset.kgProp);
    const ed = edges[ei];
    const focusEdge = () => {
      kgSvg?.classList.add("has-hover");
      el.classList.add("is-hovered");
      if(capEl && ed){
        capEl.innerHTML = `<span class="mono" style="font-weight:650;margin-right:6px">${esc(ed.evidence.id)}</span>${markedHTML(ed.evidence.marked)} <span class="mono" style="margin-left:8px;color:var(--signal-positive)">${fmt(ed.eff.margin)} · Gap ${fmt(ed.eff.gap)}</span>`;
      }
    };
    const blurEdge = () => {
      kgSvg?.classList.remove("has-hover");
      el.classList.remove("is-hovered");
      if(capEl) capEl.innerHTML = defaultCaption;
    };
    el.addEventListener("mouseenter", focusEdge);
    el.addEventListener("mouseleave", blurEdge);
    el.addEventListener("focus", focusEdge);
    el.addEventListener("blur", blurEdge);
    el.onclick = () => startLivePipeline(propIdx, true);
    el.onkeydown = ev => {
      if(ev.key === "Enter" || ev.key === " "){
        ev.preventDefault();
        startLivePipeline(propIdx, true);
      }
    };
  });
}

function renderIOLogExplorer(){
  const resultsEl = $("ioResults");
  const data = state.logInsights;
  if(!resultsEl) return;
  if(!data){
    resultsEl.innerHTML = `<div class="io-result-card"><p class="muted">Chưa nạp dữ liệu phân tích log thực nghiệm.</p></div>`;
    return;
  }

  const domains = ["all", ...new Set((data.confused_pairs || []).map(p => p.domain))];
  const filteredPairs = (data.confused_pairs || []).filter(p => ioState.logDomainFilter === "all" || p.domain === ioState.logDomainFilter);

  const benchHTML = (data.benchmarks || []).map(b => `
    <article class="io-log-bench">
      <div class="io-log-bench-head">
        <strong>${esc(b.domain)}</strong>
        <span class="muted">${esc(b.subtitle)}</span>
      </div>
      <div class="io-log-bars">
        ${b.bars.map(bar => {
          const low = bar.f1 < 65;
          const mid = bar.f1 < 88 && !low;
          const col = low ? "var(--signal-error)" : mid ? "var(--signal-negative)" : "var(--signal-positive)";
          return `<div class="io-log-bar-row">
            <span class="mono">${esc(bar.label)}</span>
            <div class="io-log-bar-track"><span style="width:${Math.max(4, bar.f1).toFixed(1)}%;background:${col}"></span></div>
            <b class="mono" style="color:${col}">${bar.f1.toFixed(1)}%</b>
          </div>`;
        }).join("")}
      </div>
      <p class="io-log-note">${esc(b.note)}</p>
    </article>`).join("");

  const pairsHTML = filteredPairs.map(cp => {
    const idx = data.confused_pairs.indexOf(cp);
    const rate = cp.total ? Math.round(cp.count / cp.total * 100) : 0;
    return `<div class="io-log-pair">
      <div class="io-log-pair-main">
        <div class="io-log-pair-top">
          <span class="io-log-domain-tag">${esc(cp.domain)}</span>
          <span class="io-log-pair-rels"><strong>${esc(nice(cp.gold))}</strong> <span class="muted">→ bị nhầm thành</span> <strong style="color:var(--signal-error)">${esc(nice(cp.pred))}</strong></span>
          <span class="io-log-count mono">${cp.count}/${cp.total} (${rate}%)</span>
        </div>
        <p class="io-log-mech">${esc(cp.mechanism)}</p>
      </div>
      <button type="button" class="io-inspect-btn" data-try-confused="${idx}" title="Nạp câu lỗi thật này vào bàn thử nghiệm và chạy checkpoint">Thử ngay ▶</button>
    </div>`;
  }).join("");

  const limHTML = (data.limitations || []).map(lim => `
    <div class="io-log-limit">
      <div class="io-log-limit-head">
        <span class="mono io-log-step-pill">${esc(lim.step_label)}</span>
        <strong>${esc(lim.title)}</strong>
        <button type="button" class="io-diag-jump" data-jump-step="${lim.step}">Mở bước ${String(lim.step + 1).padStart(2, "0")} ▶</button>
      </div>
      <p class="io-log-mech">${esc(lim.summary)}</p>
      <div class="io-log-stat mono">${esc(lim.evidence_stat)}</div>
    </div>`).join("");

  resultsEl.innerHTML = `<div class="io-log-explorer">
    <section class="io-log-section">
      <div class="io-log-sec-head">
        <h3>1 · Suy thoái F1 theo độ mở ứng viên (m) &amp; chéo miền</h3>
        <span class="mono muted">${esc(data.checkpoint_source || "")}</span>
      </div>
      <div class="io-log-bench-grid">${benchHTML}</div>
    </section>
    <div class="io-log-bottom-grid">
      <section class="io-log-section">
        <div class="io-log-sec-head">
          <h3>2 · Top cặp quan hệ nhầm lẫn thật trích từ Log</h3>
          <div class="io-log-filters">${domains.map(d => `<button type="button" class="io-filter-pill ${ioState.logDomainFilter === d ? "active" : ""}" data-log-domain="${esc(d)}">${d === "all" ? "Tất cả" : esc(d)}</button>`).join("")}</div>
        </div>
        <div class="io-log-pair-list">${pairsHTML}</div>
      </section>
      <section class="io-log-section">
        <div class="io-log-sec-head">
          <h3>3 · 5 hạn chế cốt lõi của kiến trúc G-NSR</h3>
          <span class="muted" style="font-size:10.5px">Tổng hợp từ audit log &amp; paper</span>
        </div>
        <div class="io-log-limit-list">${limHTML}</div>
      </section>
    </div>
  </div>`;

  resultsEl.querySelectorAll("[data-log-domain]").forEach(btn => btn.onclick = () => {
    ioState.logDomainFilter = btn.dataset.logDomain;
    renderIOLogExplorer();
  });
  resultsEl.querySelectorAll("[data-try-confused]").forEach(btn => btn.onclick = () => {
    if(state.pending) return;
    const cp = data.confused_pairs[Number(btn.dataset.tryConfused)];
    if(!cp?.sample) return;
    const schMap = new Map(ioAllSchemas().map(s => [s.relation, s]));
    const pickedSchemas = cp.sample.relations.map(r => schMap.get(r)).filter(Boolean);
    if(pickedSchemas.length < 2){
      notify("Không tìm thấy đủ schema ứng viên cho mẫu lỗi này.", true);
      return;
    }
    ioState.cards = [{id: "E1", marked: cp.sample.marked, active: true, gold: cp.sample.gold}];
    ioState.activeCardId = "E1";
    ioState.schemas = clone(pickedSchemas);
    ioState.dirty = true;
    ioState.outputView = "cards";
    if($("ioSentenceInput")) $("ioSentenceInput").value = parseMarkedToSpans(cp.sample.marked).plain;
    setEditingSentence(false);
    renderSentenceTabs();
    renderTaggerStage(false);
    renderIORelations();
    commitAndRun(false);
  });
  resultsEl.querySelectorAll("[data-jump-step]").forEach(btn => btn.onclick = () => {
    const step = Number(btn.dataset.jumpStep);
    startLivePipeline(state.selected || 0, true, step, step === 5 ? (goldForEvidence(trace(), 0) ? "gold" : "xray") : null);
  });
}

function highlightActiveOutputCard(scroll = false){
  const resultsEl = $("ioResults");
  if(!resultsEl || ioState.outputView !== "cards") return;
  const cards = resultsEl.querySelectorAll(".io-result-card[data-card-id]");
  let matched = null;
  cards.forEach(el => {
    const isActive = el.dataset.cardId === ioState.activeCardId;
    el.classList.toggle("is-active-card", isActive);
    if(isActive) matched = el;
  });
  if(scroll && matched){
    matched.scrollIntoView({behavior: state.reduced ? "auto" : "smooth", block: "nearest"});
  }
}

function renderIOOutput(){
  const resultsEl = $("ioResults"), metaEl = $("ioOutputMeta"), dlg = $("ioOutputDialog");
  if(!resultsEl || !state.bundle) return;
  if(dlg) dlg.dataset.outputView = ioState.outputView;
  const t = trace();
  const other = state.bundle[state.mode === "global" ? "baseline" : "global"];
  $("ioLocalBtn").classList.toggle("active", state.mode === "local");
  $("ioGlobalBtn").classList.toggle("active", state.mode === "global");
  $("ioLocalBtn").setAttribute("aria-pressed", state.mode === "local");
  $("ioGlobalBtn").setAttribute("aria-pressed", state.mode === "global");
  $("ioOutCardsBtn")?.classList.toggle("active", ioState.outputView === "cards");
  $("ioOutGraphBtn")?.classList.toggle("active", ioState.outputView === "graph");
  $("ioOutLogBtn")?.classList.toggle("active", ioState.outputView === "logs");
  $("ioOutCardsBtn")?.setAttribute("aria-pressed", String(ioState.outputView === "cards"));
  $("ioOutGraphBtn")?.setAttribute("aria-pressed", String(ioState.outputView === "graph"));
  $("ioOutLogBtn")?.setAttribute("aria-pressed", String(ioState.outputView === "logs"));

  const diags = t.evidence.map((_, ei) => diagnoseEvidence(t, ei));
  const withGold = diags.filter(d => !!d.gold);
  const wrongCnt = diags.filter(d => d.status === "wrong").length;
  const accTag = withGold.length
    ? (wrongCnt
      ? ` · <span style="color:var(--signal-error);font-weight:650">Đúng ${withGold.length - wrongCnt}/${withGold.length}</span>`
      : ` · <span style="color:var(--signal-positive);font-weight:650">Đúng ${withGold.length}/${withGold.length}</span>`)
    : "";
  const seen = seenTrainSet();
  const seenCnt = t.relations.filter(r => seen.has(r)).length;
  const poolTag = seenCnt === 0 ? ` · <span style="color:var(--signal-positive)">Chưa học (Zero-shot)</span>` : ` · <span style="color:var(--signal-negative)">Có ${seenCnt} nhãn đã học</span>`;
  const sec = state.bundle.seconds != null ? ` · ${state.bundle.seconds}s` : "";
  const tcTag = t.metadata?.use_type_constraints === false ? " · Tắt (...)" : "";
  const dualTag = ioState.useDuality ? "" : " · Chỉ s⁺";
  metaEl.innerHTML = `${t.evidence.length} câu · ${t.relations.length} quan hệ${poolTag}${tcTag}${dualTag}${accTag}${sec}`;

  if(ioState.outputView === "logs"){
    renderIOLogExplorer();
    return;
  }
  if(ioState.outputView === "graph"){
    renderIOKnowledgeGraph(t, other);
    if(ioState.dirty){
      resultsEl.insertAdjacentHTML("afterbegin", `<div class="io-stale-banner"><span>Đầu vào hoặc danh sách quan hệ vừa thay đổi — đồ thị bên dưới đang hiển thị kết quả của lần chạy trước.</span><button type="button" id="ioRerunInModalBtn" class="io-run-btn">▶ Chạy lại</button></div>`);
      $("ioRerunInModalBtn").onclick = () => commitAndRun(false);
    }
    return;
  }

  const staleHTML = ioState.dirty
    ? `<div class="io-stale-banner"><span>Đầu vào vừa thay đổi — đây là kết quả lần chạy trước.</span><button type="button" id="ioRerunInModalBtn" class="io-run-btn">▶ Chạy lại</button></div>`
    : "";

  let ei = t.evidence.findIndex(e => e.id === ioState.modalCardId);
  if(ei < 0) ei = Math.max(0, t.evidence.findIndex(e => e.id === ioState.activeCardId));
  if(ei < 0) ei = 0;
  const e = t.evidence[ei];
  if(!e){
    resultsEl.innerHTML = staleHTML;
    return;
  }
  ioState.modalCardId = e.id;

  const diag = diags[ei];
  const eff = diag.eff;
  const maxAbs = Math.max(0.01, ...eff.order.map(o => Math.abs(o.score)));
  const topKind = schemaTagKind(eff.relation);
  const topFriendly = FRIENDLY[eff.relation];
  const topTitle = topFriendly || eff.relation;
  const topSub = topFriendly ? `<div class="io-rank-sub mono">${esc(eff.relation)}</div>` : "";
  const isGoldWrong = diag.status === "wrong";
  const isGoldRight = diag.status === "correct" || diag.matched;
  const heroKicker = isGoldWrong
    ? `DỰ ĐOÁN #1 · ✗ NHÃN CHUẨN: ${diag.gold === "__none__" ? "∅ KHÔNG CÓ QUAN HỆ" : nice(diag.gold).toUpperCase()}`
    : isGoldRight
    ? `✓ QUAN HỆ CHÍNH XÁC · HẠNG #1`
    : `QUAN HỆ DỰ ĐOÁN · HẠNG #1`;

  const evTabsHTML = t.evidence.length > 1
    ? `<div class="io-rank-ev-tabs" role="tablist" aria-label="Chọn câu xem xếp hạng">${t.evidence.map((ev, idx) => {
        const d = diags[idx];
        const dotCls = d.status === "wrong" ? "err" : d.status === "correct" ? "zs" : "";
        return `<button type="button" class="io-rank-ev-tab ${ev.id === e.id ? "active" : ""}" data-modal-ev="${esc(ev.id)}" role="tab" aria-selected="${ev.id === e.id}">${dotCls ? `<i class="io-dot ${dotCls}"></i>` : ""}${esc(ev.id)}</button>`;
      }).join("")}</div>`
    : "";

  const rankingRowsHTML = eff.order.map(({score, ri}, rank) => {
    const rel = t.relations[ri];
    const fr = nice(rel);
    const kind = schemaTagKind(rel);
    const isTop = rank === 0;
    const isGoldRow = diag.gold === rel;
    const goldStar = isGoldRow ? `<span class="io-gold-star" title="Nhãn chuẩn">★ Chuẩn</span>` : "";
    const pVal = Number(t.positive_logits[ei][ri]);
    const pLog = (pVal >= 0 ? "+" : "") + fmt(pVal), nLog = fmt(t.negative_logits[ei][ri]);
    const rowTitle = `${rel} · s⁺ = ${pLog}, s⁻ = ${nLog}, Điểm = ${fmt(score)}`;
    const rawSub = FRIENDLY[rel] ? `<small class="io-rank-raw mono">${esc(rel)}</small>` : "";
    return `<button type="button" class="io-rank-row ${isTop ? "is-top" : ""} ${isTop && isGoldWrong ? "is-wrong" : ""} ${isGoldRow ? "is-gold" : ""}" data-io-inspect-prop="${ei * t.relations.length + ri}" title="${esc(rowTitle)}">
      <span class="io-rank-num mono">#${rank + 1}</span>
      <span class="io-rank-name"><span class="io-dot ${kind}"></span><span class="io-rank-name-wrap"><strong>${esc(fr)}</strong>${rawSub}</span>${goldStar}</span>
      ${ioSignedBar(score, maxAbs)}
      <span class="io-rank-score mono">${score >= 0 ? "+" : ""}${fmt(score)}</span>
    </button>`;
  }).join("");

  resultsEl.innerHTML = `${staleHTML}
    <div class="io-rank-modal-body">
      ${evTabsHTML}
      <div class="io-rank-sentence">${markedHTML(e.marked)}</div>
      <div class="io-rank-hero ${isGoldWrong ? "is-wrong" : ""}">
        <div class="io-rank-kicker mono">${esc(heroKicker)}</div>
        <div class="io-rank-winner"><span class="io-dot ${topKind}"></span><span>${esc(topTitle)}</span></div>
        ${topSub}
        <div class="io-rank-triple">
          <span class="entity-name entity-head">${esc(e.head)}</span>
          <span class="muted">→</span>
          <span class="io-rank-score-pill mono">Score ${eff.margin >= 0 ? "+" : ""}${fmt(eff.margin)}</span>
          <span class="muted">→</span>
          <span class="entity-name entity-tail">${esc(e.tail)}</span>
        </div>
      </div>
      <div class="io-rank-section">
        <div class="io-rank-list-head">
          <span>Ranking Score</span>
          <span class="mono muted">${ioState.useDuality ? "s⁺ − s⁻" : "Chỉ nhánh s⁺"}</span>
        </div>
        <div class="io-rank-list">${rankingRowsHTML}</div>
      </div>
      <div class="io-rank-foot">
        <button type="button" class="io-inspect-btn" data-io-live-ev="${esc(e.id)}">Xem 10 bước suy luận ▶</button>
      </div>
    </div>`;

  if($("ioRerunInModalBtn")) $("ioRerunInModalBtn").onclick = () => commitAndRun(false);
  resultsEl.querySelectorAll("[data-modal-ev]").forEach(btn => btn.onclick = () => {
    ioState.modalCardId = btn.dataset.modalEv;
    renderIOOutput();
  });
  resultsEl.querySelectorAll("[data-io-live-ev]").forEach(btn => btn.onclick = () => {
    startLivePipeline(winningPropIndexForCard(btn.dataset.ioLiveEv), true);
  });
  resultsEl.querySelectorAll("[data-io-inspect-prop]").forEach(row => row.onclick = () => {
    startLivePipeline(Number(row.dataset.ioInspectProp), false);
  });
}

function renderIOWorkbench(){
  if(!state.bundle) return;
  renderSentenceTabs();
  renderTaggerStage(false);
  renderIORelations();
  renderIOFooter();
  renderIOOutput();
}

function commitAndRun(autoplay = false, keepCaseName = false){
  if(state.pending) return false;
  const active = ioState.cards.filter(c => c.active);
  if(active.length < 1 || active.length > 8){
    notify("Cần từ 1 đến 8 câu đang bật.", true);
    return false;
  }
  for(const c of active){
    const check = validateMarkedClient(c.marked);
    if(!check.ok){
      notify(`${c.id}: ${check.error}`, true);
      ioState.activeCardId = c.id;
      const plain = parseMarkedToSpans(c.marked).plain;
      if($("ioSentenceInput")) $("ioSentenceInput").value = plain;
      if(!plain.trim()) setEditingSentence(true, true);
      renderSentenceTabs();
      renderTaggerStage(false);
      return false;
    }
  }
  if(ioState.schemas.length < 2 || ioState.schemas.length > 15){
    notify("Cần chọn từ 2 đến 15 quan hệ ứng viên.", true);
    return false;
  }
  ioState.autoPlayAfterRun = autoplay;
  ioState.awaitingResult = !autoplay;
  const next = clone(state.config);
  next.cards = clone(ioState.cards);
  next.schemas = clone(ioState.schemas);
  next.use_type_constraints = ioState.useTypeConstraints;
  if(ioState.dirty && !keepCaseName) next.case_name = "Tùy chỉnh (I/O)";
  requestRun(next);
  return true;
}

function launchLiveDemo(){
  if(state.pending) return;
  const card = activeCard();
  if(!card) return;
  if(!card.active){
    card.active = true;
    markIODirty();
  }
  if(ioState.dirty || !state.bundle || !trace().evidence.some(e => e.id === card.id)){
    commitAndRun(true);
    return;
  }
  startLivePipeline(winningPropIndexForCard(card.id), true);
}

function setView(view){
  state.view = view === "pipeline" ? "pipeline" : "io";
  const isIO = state.view === "io";
  if(!isIO) closeOutputDialog();
  $("app").classList.toggle("mode-io", isIO);
  $("ioWorkbench").hidden = !isIO;
  $("viewIoBtn").classList.toggle("active", isIO);
  $("viewPipeBtn").classList.toggle("active", !isIO);
  $("viewIoBtn").setAttribute("aria-selected", String(isIO));
  $("viewPipeBtn").setAttribute("aria-selected", String(!isIO));
  if(isIO){
    state.playing = false;
    renderIOWorkbench();
    resize();
  }else{
    renderCards();
    renderScene(false);
    renderInspector();
    renderPlayer();
    resize();
  }
}

function initIO(){
  $("viewIoBtn").onclick = () => setView("io");
  $("viewPipeBtn").onclick = () => setView("pipeline");
  $("ioLocalBtn").onclick = () => setMode("local");
  $("ioGlobalBtn").onclick = () => setMode("global");
  $("ioOutCardsBtn").onclick = () => {
    ioState.outputView = "cards";
    renderIOOutput();
  };
  $("ioOutGraphBtn").onclick = () => {
    ioState.outputView = "graph";
    renderIOOutput();
  };
  $("ioOutLogBtn").onclick = () => {
    ioState.outputView = "logs";
    renderIOOutput();
  };
  $("ioTypeConstraintsBtn").onclick = () => {
    if(state.pending) return;
    const prev = ioState.useTypeConstraints;
    ioState.useTypeConstraints = !prev;
    renderIORelations();
    if(!commitAndRun(false, !ioState.dirty)){
      ioState.useTypeConstraints = prev;
      renderIORelations();
    }
  };
  $("ioDualityBtn").onclick = () => {
    ioState.useDuality = !ioState.useDuality;
    renderIORelations();
    renderTaggerStage(false);
    renderIOFooter();
    renderIOOutput();
  };
  $("ioBrushHead").onclick = () => setBrush("H");
  $("ioBrushTail").onclick = () => setBrush("T");
  $("ioClearSpansBtn").onclick = () => {
    const card = activeCard();
    if(!card) return;
    card.marked = parseMarkedToSpans(card.marked).plain;
    ioState.justTaggedRange = null;
    markIODirty();
    renderTaggerStage(false);
  };
  $("ioNewSentenceBtn").onclick = () => {
    if(ioState.cards.length >= 8){
      notify("Tối đa 8 câu trong một lần suy luận.", true);
      return;
    }
    const max = Math.max(0, ...ioState.cards.map(c => Number(c.id.replace(/\D/g, "")) || 0));
    const id = `E${max + 1}`;
    ioState.cards.push({id, marked: "", active: true, gold: null});
    ioState.activeCardId = id;
    ioState.justTaggedRange = null;
    $("ioSentenceInput").value = "";
    markIODirty();
    renderSentenceTabs();
    renderTaggerStage(false);
    setEditingSentence(true, true);
  };
  if($("ioClearRelsBtn")){
    $("ioClearRelsBtn").onclick = () => {
      if(!ioState.schemas.length) return;
      ioState.schemas = [];
      markIODirty();
      renderIORelations();
    };
  }
  $("ioTogglePickerBtn").onclick = () => {
    ioState.pickerOpen = !ioState.pickerOpen;
    renderIORelations();
    if(ioState.pickerOpen) $("ioSchemaSearch")?.focus();
  };
  if($("ioBlankSoloBtn")){
    $("ioBlankSoloBtn").onclick = () => {
      ioState.cards = [{id: "E1", marked: "", active: true, gold: null}];
      ioState.activeCardId = "E1";
      ioState.justTaggedRange = null;
      if($("ioSentenceInput")) $("ioSentenceInput").value = "";
      setBrush("H");
      markIODirty();
      renderSentenceTabs();
      renderTaggerStage(false);
      $("ioSentenceInput")?.focus();
    };
  }
  if($("ioClearInputBtn")){
    $("ioClearInputBtn").onclick = () => {
      const card = activeCard();
      if(!card) return;
      card.marked = "";
      card.gold = null;
      ioState.justTaggedRange = null;
      if($("ioSentenceInput")) $("ioSentenceInput").value = "";
      setBrush("H");
      markIODirty();
      renderTaggerStage(false);
      $("ioSentenceInput")?.focus();
    };
  }
  if($("ioSoloSentenceBtn")){
    $("ioSoloSentenceBtn").onclick = () => {
      const cur = activeCard();
      if(!cur) return;
      ioState.cards.forEach(c => { c.active = (c.id === cur.id); });
      markIODirty();
      renderSentenceTabs();
    };
  }
  document.addEventListener("pointerdown", ev => {
    if(ioState.pickerOpen && !ev.target.closest("#ioTierRelations")){
      ioState.pickerOpen = false;
      renderIORelations();
    }
  });
  $("ioSentenceInput").oninput = handleSentenceTextInput;
  $("ioSentenceInput").addEventListener("keydown", ev => {
    if(ev.key === "Enter" && !ev.shiftKey && !ev.ctrlKey && !ev.metaKey){
      ev.preventDefault();
      $("ioSentenceInput").blur();
    }
  });
  $("ioSchemaSearch").oninput = renderIORelations;
  if($("ioRepoAllBtn")){
    $("ioRepoAllBtn").onclick = () => {
      ioState.repoTab = "all";
      renderIORelations();
    };
  }
  $("ioRepoUnseenBtn").onclick = () => {
    ioState.repoTab = "unseen";
    renderIORelations();
  };
  $("ioRepoSeenBtn").onclick = () => {
    ioState.repoTab = "seen";
    renderIORelations();
  };
  $("ioRunBtn").onclick = () => commitAndRun(false);
  $("ioLiveDemoBtn").onclick = launchLiveDemo;
  $("ioOpenOutputBtn").onclick = () => openOutputDialog();
  window.addEventListener("resize", () => {
    if(state.view === "io") renderIORelations();
  });

  const stage = $("ioTaggerStage");
  stage.addEventListener("dblclick", ev => {
    if(!ev.target.closest("[data-tok-idx]")) setEditingSentence(true, true);
  });
  stage.addEventListener("pointermove", ev => {
    if(!ioState.drag) return;
    const hit = document.elementFromPoint(ev.clientX, ev.clientY)?.closest("[data-tok-idx]");
    if(hit){
      const nextIdx = Number(hit.dataset.tokIdx);
      if(nextIdx !== ioState.drag.currentIdx){
        ioState.drag.currentIdx = nextIdx;
        paintDragPreview();
      }
    }
  });
  const finishDrag = ev => {
    if(!ioState.drag) return;
    const {startIdx, currentIdx} = ioState.drag;
    ioState.drag = null;
    if(stage.hasPointerCapture(ev.pointerId)) stage.releasePointerCapture(ev.pointerId);
    applyTokenRange(startIdx, currentIdx);
  };
  stage.addEventListener("pointerup", finishDrag);
  stage.addEventListener("pointercancel", () => {
    ioState.drag = null;
    $("ioTokenWrap")?.querySelectorAll(".is-preview").forEach(el => el.classList.remove("is-preview", "prev-H", "prev-T"));
  });

  if(typeof ResizeObserver !== "undefined"){
    new ResizeObserver(() => {
      if(state.view === "io") drawIOArc(false);
    }).observe(stage);
  }

  $("ioWorkbench").addEventListener("keydown", ev => {
    if(ev.key === "Escape" && ioState.pickerOpen){
      ioState.pickerOpen = false;
      renderIORelations();
      return;
    }
    if((ev.ctrlKey || ev.metaKey) && ev.key === "Enter"){
      ev.preventDefault();
      commitAndRun(false);
    }
  });
}
