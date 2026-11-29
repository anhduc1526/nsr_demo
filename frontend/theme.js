/* Semantic colors shared by SVG, controls and dialogs. No canvas filter. */
const SVG_COLORS={
  '#2b5e92':'--accent','#a35e46':'--negative','#637583':'--vector-muted',
  '#242b34':'--text','#606c79':'--muted','#c4ced8':'--wire',
  '#ffffff':'--surface','#fff':'--surface','#f4f6f8':'--soft',
  '#e6eef7':'--accent-soft','#eaf0f7':'--accent-soft','#f0f4f8':'--accent-soft',
  '#edf3f8':'--accent-soft','#f7eee9':'--negative-soft',
  '#f7f8fa':'--soft','#e9edef':'--soft','#e6eaed':'--soft',
  '#a7bbcf':'--wire-strong','#adc0d2':'--wire-strong','#b6c7d8':'--wire-strong',
  '#8fa8c0':'--wire-strong','#cbd3dc':'--wire-quiet','#b2bcc6':'--vector-muted',
  '#bec8d1':'--vector-muted','#aebac5':'--wire','#aeb9c4':'--wire',
  '#c8d7e6':'--wire-quiet'
};
function semanticSVG(markup){return markup.replace(/#[a-f0-9]{3,8}\b/gi,color=>SVG_COLORS[color.toLowerCase()]?`var(${SVG_COLORS[color.toLowerCase()]})`:color);}
function initializeTheme(){
  let theme='dark';try{theme=localStorage.getItem('gnsr-theme')||'dark';}catch{}
  const button=document.createElement('button');button.id='themeBtn';button.className='icon-button';
  document.querySelector('.top-actions').prepend(button);
  function apply(value){
    document.documentElement.dataset.theme=value;
    button.setAttribute('aria-label',value==='dark'?'Chuyển sang giao diện sáng':'Chuyển sang giao diện tối');
    button.title=value==='dark'?'Giao diện sáng':'Giao diện tối';button.setAttribute('aria-pressed',String(value==='dark'));
    button.innerHTML=value==='dark'?'<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></svg>':'<svg viewBox="0 0 24 24"><path d="M20 15.2A8.5 8.5 0 0 1 8.8 4 8.5 8.5 0 1 0 20 15.2Z"/></svg>';
    // Match Streamlit's surrounding gutter to the component, too.
    try{
      parent.document.documentElement.dataset.gnsrTheme=value;
      if(!parent.document.getElementById('gnsr-theme-style')){
        const style=parent.document.createElement('style');style.id='gnsr-theme-style';
        style.textContent='html[data-gnsr-theme="dark"],html[data-gnsr-theme="dark"] body,html[data-gnsr-theme="dark"] [data-testid="stAppViewContainer"],html[data-gnsr-theme="dark"] .stApp{background:#09090B!important}';
        parent.document.head.appendChild(style);
      }
    }catch{}
    try{localStorage.setItem('gnsr-theme',value);}catch{}
  }
  button.onclick=()=>{theme=theme==='dark'?'light':'dark';apply(theme);};apply(theme);
}
/* Paint connectors, moving data, then components. Preserve inherited motion
   wrappers when relocating an element, without duplicating interactive IDs. */
function separateSceneLayers(root){
  const wires=document.createElementNS(NS,'g'),actors=document.createElementNS(NS,'g');
  wires.classList.add('scene-wires');actors.classList.add('scene-actors');
  function relocate(el,layer){let content=el;
    for(let ancestor=el.parentElement;ancestor&&ancestor!==root;ancestor=ancestor.parentElement){
      if(!ancestor.hasAttribute('data-motion'))continue;
      const wrapper=document.createElementNS(NS,'g');
      for(const attribute of ancestor.attributes)if(attribute.name.startsWith('data-')||attribute.name==='transform')wrapper.setAttribute(attribute.name,attribute.value);
      wrapper.appendChild(content.cloneNode(true));content=wrapper;
    }
    if(content===el){layer.appendChild(el);}else{layer.appendChild(content);el.remove();}
  }
  // Actors first so their descendants are never pulled out as connectors.
  [...root.querySelectorAll('[data-motion="move"],[data-motion="follow"]')].forEach(el=>relocate(el,actors));
  [...root.querySelectorAll('path')].forEach(el=>relocate(el,wires));
  wires.setAttribute('pointer-events','none');actors.setAttribute('pointer-events','none');
  root.prepend(actors);root.prepend(wires);
}
