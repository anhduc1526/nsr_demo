/* Timeline-driven SVG: the same frame is reproduced by play, pause and scrubbing. */
"use strict";
const Motion = {
  reveal(html,a=.05,b=.18,dy=12){return `<g data-motion="reveal" data-a="${a}" data-b="${b}" data-dy="${dy}">${html}</g>`;},
  move(html,x0,y0,x1,y1,a,b,arc=0){return `<g data-motion="move" data-a="${a}" data-b="${b}" data-x0="${x0}" data-y0="${y0}" data-x1="${x1}" data-y1="${y1}" data-arc="${arc}">${html}</g>`;},
  draw(d,a,b,color=COLOR.line,width=2){return `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" data-motion="draw" data-a="${a}" data-b="${b}"/>`;},
  grow(html,a,b,x,y){return `<g data-motion="grow" data-a="${a}" data-b="${b}" data-x="${x}" data-y="${y}">${html}</g>`;},
  window(html,a,b){return `<g data-motion="window" data-a="${a}" data-b="${b}">${html}</g>`;},
  phases(labels){return labels.map((label,i)=>`<g data-motion="phase" data-a="${i/labels.length}" data-b="${(i+1)/labels.length}"><circle cx="${44+i*310}" cy="22" r="3" fill="${COLOR.accent}"/>${text(57+i*310,28,label,16,COLOR.muted)}</g>`).join('');},
  scatter(html,x,y,fromX,fromY,a,b){return `<g data-motion="scatter" data-a="${a}" data-b="${b}" data-x="${x}" data-y="${y}" data-from-x="${fromX}" data-from-y="${fromY}">${html}</g>`;},
  follow(html,path,a,b){return `<g data-motion="follow" data-path="${path}" data-a="${a}" data-b="${b}">${html}</g>`;},
  sum(values,times,x,y){return `<text x="${x}" y="${y}" fill="var(--text)" font-size="21" text-anchor="middle" data-motion="sum" data-values='${JSON.stringify(values)}' data-times='${JSON.stringify(times)}' font-family="JetBrains Mono,monospace">0.000</text>`;},
  bind(){this.items=[...document.querySelector('.canvas-wrap').querySelectorAll('[data-motion]')].map(el=>({el,d:el.dataset,length:el.dataset.motion==='draw'?el.getTotalLength():0,path:el.dataset.motion==='follow'?this.path(el.dataset.path):null}));},
  path(d){const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',d);return path;},
  update(){
    const p=state.reduced?1:Math.min(1,(state.time%STEP_SECONDS)/(STEP_SECONDS-.02));
    for(const {el,d,length,path} of this.items||[]){
      const u=Math.max(0,Math.min(1,(p-Number(d.a))/(Number(d.b)-Number(d.a)||1))),e=u*u*(3-2*u);
      if(d.motion==='scatter'){const spring=u===1?1:1-Math.pow(1-u,3)*Math.cos(u*4.5);el.style.opacity=Math.min(1,u*5);el.setAttribute('transform',`translate(${(Number(d.fromX)-Number(d.x))*(1-spring)} ${(Number(d.fromY)-Number(d.y))*(1-spring)})`);el.style.pointerEvents=u<.85?'none':'';}
      if(d.motion==='follow'){const point=path.getPointAtLength(path.getTotalLength()*u);el.style.opacity=p>=+d.a&&p<=+d.b?Math.min(1,u*12,(1-u)*12):0;el.setAttribute('transform',`translate(${point.x} ${point.y})`);}
      if(d.motion==='sum'){const values=JSON.parse(d.values),times=JSON.parse(d.times);el.textContent=values.reduce((total,value,i)=>total+(p>=times[i]?value:0),0).toFixed(3);}
      if(d.motion==='fill'){el.style.width=`${Number(d.value)*e}%`;}
      if(d.motion==='bar'){el.setAttribute('transform',`translate(0 ${d.y}) scale(1 ${e}) translate(0 ${-d.y})`);}
      if(d.motion==='reveal'){el.style.opacity=e;el.setAttribute('transform',`translate(0 ${(1-e)*Number(d.dy)})`);el.style.pointerEvents=e<.8?'none':'';}
      if(d.motion==='move'){const visible=p>=Number(d.a)&&p<=Number(d.b)+.025;el.style.opacity=visible?Math.min(1,u*10,(1-u)*10+.25):0;el.setAttribute('transform',`translate(${+d.x0+(d.x1-d.x0)*e} ${+d.y0+(d.y1-d.y0)*e-Math.sin(e*Math.PI)*Number(d.arc)})`);el.style.pointerEvents='none';}
      if(d.motion==='draw'){el.style.strokeDasharray=length;el.style.strokeDashoffset=(1-e)*length;el.style.opacity=u===0?0:1;}
      if(d.motion==='grow'){el.setAttribute('transform',`translate(${d.x} ${d.y}) scale(${e} 1) translate(${-d.x} ${-d.y})`);el.style.opacity=u===0?0:1;}
      if(d.motion==='window'){el.style.opacity=p>=+d.a&&p<=+d.b?1:0;el.style.pointerEvents=p>=+d.a&&p<=+d.b?'':'none';}
      if(d.motion==='phase'){const active=p>=+d.a&&(p<+d.b||+d.b===1);el.style.opacity=1;const label=el.querySelector('text'),dot=el.querySelector('circle');if(label)label.setAttribute('fill',active?'var(--text)':'var(--muted)');if(dot)dot.setAttribute('fill',active?'var(--signal-positive)':'var(--muted)');}
    }
  }
};
function numberTile(value,x,y,w=66,h=48,color=COLOR.accent,selected=false){
  const label=Number(value).toFixed(2),size=fitSize(label,w-18,w>=100&&h>=60?26:20,'JetBrains Mono');
  return `<g class="numeric-tile"><title>${esc(value)}</title><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="none"/>${text(x+w/2,y+h/2+size*.34,label,size,selected?color:COLOR.text,'middle','font-family="JetBrains Mono,monospace"')}<line x1="${x+7}" y1="${y+h-2}" x2="${x+w-7}" y2="${y+h-2}" stroke="${selected?color:'var(--wire-quiet)'}" stroke-width="${selected?3:1}"/></g>`;
}
function vectorTiles(values,x,y,w=330,options={}){
  const requested=Math.min(options.count||6,values.length),capacity=requested===values.length&&!options.more&&w/requested>=64?requested:Math.max(1,Math.floor((w-20)/68));
  const n=Math.min(requested,capacity),more=values.length>n||options.more,cw=(w-(more?20:0))/n,dim=state[options.dimensionKey||'dimension']||0;
  return Array.from({length:n},(_,i)=>`<g ${options.interactive?`data-dimension="${i}" data-dimension-key="${options.dimensionKey||'dimension'}" role="button" tabindex="0" class="number-cell" aria-label="Xem ô số ${i+1}"`:''}><title>Ô ${i+1}: ${values[i]}</title>${numberTile(values[i],x+i*cw,y,cw-5,options.height||46,options.color||COLOR.accent,options.interactive&&i===dim)}</g>`).join('')+(more?text(x+w-15,y+31,'…',19,COLOR.muted):'');
}
function packet(label,color=COLOR.accent,w=84){const size=fitSize(label,w-20,18);return `<rect x="${-w/2}" y="-20" width="${w}" height="40" rx="6" fill="var(--surface)" stroke="${color}" stroke-width="1.8"/>${text(0,size*.34,label,size,color,'middle')}`;}
function sceneTabs(items,key,x=45,y=61,width=140,gap=10){return items.map((item,i)=>{const tx=x+i*(width+gap);return `<g data-view-key="${key}" data-view-value="${esc(item.value)}" role="button" tabindex="0" class="scene-tab" aria-label="${esc(item.label)}">${box(tx,y,width,35,'',state[key]===item.value?'#e6eef7':'#fff',state[key]===item.value?COLOR.accent:COLOR.line)}${text(tx+width/2,y+23,item.label,fitSize(item.label,width-16,14),state[key]===item.value?COLOR.accent:COLOR.muted,'middle')}</g>`;}).join('');}

function signal(color){return `<circle r="4" fill="${color}"/><path d="M-11 0H-6" stroke="${color}" stroke-width="2"/>`;}
