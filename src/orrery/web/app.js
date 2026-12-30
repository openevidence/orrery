import {StarMap} from './starmap.js?v=2';
import {icon,mount} from './icons.js?v=1';
import {createResearch} from './research.js?v=1';
import {layoutControls} from './layouts.js?v=1';
import {createJarvis} from './copilot.js?v=1';

let assistant, research;
const $$=sel=>[...document.querySelectorAll(sel)];
const el=id=>document.getElementById(id), esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=n=>Number(n).toLocaleString('en-US'), short=n=>n>=1e6?`${+(n/1e6).toFixed(2)}M`:n>=1e3?`${+(n/1e3).toFixed(1)}k`:fmt(n), pct=(v,n)=>!n?'0%':v/n<.001&&v?'<0.1%':(100*v/n).toFixed(1)+'%';
const clamp=(v,l,h)=>Math.min(h,Math.max(l,v));
const pretty=s=>String(s??'').replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const plural=(n,s='cell')=>`${fmt(n)} ${s}${n===1?'':'s'}`;
const sig=x=>x==null?'—':Number(x).toFixed(3);
const S={m:null,focus:'view',history:[],space:'',results:{},latest:null,displayed:null,maps:[],layouts:{},tours:{},defaults:{},copilot:{configured:false},by:'',filters:{},labels:true,cam:{x:.5,y:.5,s:1},width:1,height:1,dpr:1,fit:1,tool:'pan',ab:[null,null],active:0,view:null,mark:null,cell:null,links:[],layer:null,mode:'',log:[],flight:null};
mount();

let frameId=0,wheel=null,lastLayout=0,maskDirty=true,selectionDraft=null,fly=null,drag=null,throwV=null,hoverTimer,viewTimer,loadSeq=0,viewSeq=0,pickSeq=0,infoTimer;
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
const canvas=el('overlay'),ctx=canvas.getContext('2d'),controls=el('controls');

function notice(msg,error=false){
 clearTimeout(infoTimer);let box=el('message');box.hidden=!msg;box.classList.toggle('error',error);
 box.innerHTML=`<span>${esc(msg)}</span><button aria-label="Dismiss">${icon('close')}</button>`;
 box.querySelector('button').onclick=()=>box.hidden=true;
 if(!error)infoTimer=setTimeout(()=>box.hidden=true,4200);
 if(S.view)reserveOverlay();
}
const fail=err=>notice(err?.message||String(err),true);
function api(name,body={},signal){return requestJSON('/call/'+name,body,signal)}
async function requestJSON(url,body,signal){
 let r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal});
 let result=await r.json().catch(()=>null);
 if(!r.ok||!result)throw new Error(result?.error||'Request failed. Try again.');
 return result;
}
const scope=()=>({atlas:S.m.id,rev:S.m.rev,by:S.by,filters:S.filters,layer:S.layer?.token});
const world=(x,y,c=S.cam)=>[c.x+(x-S.width/2)/c.s,c.y+(y-S.height/2)/c.s];
const screen=(x,y)=>[S.width/2+(x-S.cam.x)*S.cam.s,S.height/2+(y-S.cam.y)*S.cam.s];
const bounds=()=>[...world(0,0),...world(S.width,S.height)];
const zoom=()=>S.cam.s/S.fit;
const can=name=>S.m?.capabilities?.tools?.includes(name);
const spaceLabel=sp=>S.m?.capabilities?.space_names?.[sp]||pretty(sp||'');
const analysisSpace=()=>S.space;
function repaint(){if(!frameId)frameId=requestAnimationFrame(draw)}

let renderer,measured,shownSpace;
try{renderer=new StarMap(el('field'),repaint,fail)}catch(e){fail(e)}

function resize(){
 const w=el('sky').clientWidth,h=el('sky').clientHeight;if(!w||!h)return;
 const z=zoom();S.width=w;S.height=h;S.dpr=Math.min(window.devicePixelRatio||1,2,Math.sqrt(3400000/(w*h)));
 S.fit=Math.max(1,Math.min(w*.976,h*.895));S.cam.s=S.fit*z;fly=null;wheel=null;
 canvas.width=Math.round(w*S.dpr);canvas.height=Math.round(h*S.dpr);ctx.setTransform(S.dpr,0,0,S.dpr,0,0);
 measured=null;if(S.view)legend();maskDirty=true;repaint();scheduleView();
}
new ResizeObserver(resize).observe(el('sky'));resize();

function lockCam(c){
 c.s=clamp(c.s,S.fit*.55,256*16384);
 c.x=clamp(c.x,-.1*S.width/c.s,1+.1*S.width/c.s);
 c.y=clamp(c.y,-.1*S.height/c.s,1+.1*S.height/c.s);
 return c;
}
function travel(x=.5,y=.5,z=1,ms=770,arc=true){
 wheel=null;throwV=null;hideTip();const c={...S.cam};let dest=lockCam({x,y,s:S.fit*z});
 const distance=Math.hypot(x-c.x,y-c.y),mid=Math.min(c.s,dest.s,S.fit/Math.max(.001,distance*1.9));
 fly={from:c,to:dest,t:performance.now(),ms:reduced?0:ms,valley:arc?Math.max(0,.5*(Math.log(c.s)+Math.log(dest.s))-Math.log(mid)):0};
 repaint();
}
function magnify(mult,px=S.width*.5,py=S.height*.5,tau=55){
 hideTip();fly=null;throwV=null;
 if(!wheel){wheel={goal:Math.log(S.cam.s),t:performance.now()-8}}
 if(wheel.px!==px||wheel.py!==py){[wheel.wx,wheel.wy]=world(px,py);wheel.px=px;wheel.py=py}
 wheel.goal=clamp(wheel.goal+Math.log(mult),Math.log(.55*S.fit),Math.log(256*16384));
 wheel.tau=reduced?0:tau;wheel.last=performance.now();repaint();
}
function cameraFrame(t){
 const a=wheel,dt=clamp(t-a.t,1,80);a.t=t;
 const tau=a.tau*Math.exp(-Math.max(0,t-a.last-22)/34);
 const gap=a.goal-Math.log(S.cam.s),rem=tau?gap*Math.exp(-dt/tau):0;
 const done=Math.abs(rem)<.00022;
 const s=Math.exp(a.goal-(done?0:rem));
 S.cam={x:a.wx-(a.px-S.width*.5)/s,y:a.wy-(a.py-S.height*.5)/s,s};
 if(done){wheel=null;scheduleView()}else repaint();
}
function unpin(){if(S.focus==='cell'){S.focus='view';S.cell=null}S.mark=null;S.links=[]}
function home(){unpin();S.flight=null;travel()}

function draw(t){
 frameId=0;if(!S.m||!renderer)return;
 if(shownSpace!==analysisSpace()){shownSpace=analysisSpace();dock.refresh()}
 if(wheel)cameraFrame(t);
 if(fly){
  let a=fly,q=a.ms?clamp((t-a.t)/a.ms,0,1):1,p=a.ms<=260?1-(1-q)**3:q*q*(3-2*q),k=Math.exp(p*Math.log(a.to.s/a.from.s));
  const u=a.to.s>=a.from.s?1-(1-p)/k:p*(a.to.s/a.from.s)/k;
  S.cam={x:a.from.x+u*(a.to.x-a.from.x),y:a.from.y+u*(a.to.y-a.from.y),s:a.from.s*k*Math.exp(-4*p*(1-p)*a.valley)};
  if(q>=1){S.cam={...a.to};fly=null;scheduleView()}else repaint();
 }
 if(throwV){
  const dt=Math.min(32,t-throwV.t),a=throwV,d=Math.exp(-dt/162);a.t=t;
  S.cam.x-=a.dx*dt/S.cam.s;S.cam.y-=a.dy*dt/S.cam.s;lockCam(S.cam);
  a.dx*=d;a.dy*=d;if(Math.hypot(a.dx,a.dy)<.018){throwV=null;scheduleView()}else repaint();
 }
 const moving=!!(wheel||drag?.tool==='pan'&&drag.moved||pinch||throwV||fly);
 let aim=fly?{...fly.to,fixed:true,start:fly.from}:null;
 if(wheel){const s=Math.exp(wheel.goal);aim={x:wheel.wx-(wheel.px-S.width*.5)/s,y:wheel.wy-(wheel.py-S.height*.5)/s,s}}
 renderer.draw(S.cam,S.width,S.height,S.dpr,moving,t,aim);
 el('observatory').classList.toggle('gliding',moving||!!renderer.stopTimer);
 const ready=renderer.pending||moving||renderer.stopTimer?'streaming':'ready',field=el('field');
 if(field.dataset.state!==ready)field.dataset.state=ready;
 if(!el('load').hidden||!renderer.used)el('load').hidden=renderer.used>0||!renderer.pending;
 el('observatory').classList.toggle('near',zoom()>1.2);
 const z=(zoom()<9.96?(+zoom().toFixed(1)):Math.round(zoom()))+'×';
 if(el('level').textContent!==z)el('level').textContent=z;
 if(maskDirty){obstacles=obstacleRects();maskDirty=false}
 if(moving&&!S.mark&&!selectionDraft&&!S.ab.some(a=>a?.poly)){
  if(!canvas.hidden)canvas.hidden=true;
  if(t-lastLayout>135){drawLabels();lastLayout=t}else translateLabels();
 }else{canvas.hidden=false;paintOverlay(moving,t)}
}

function scheduleView(){
 if(!S.m)return;clearTimeout(viewTimer);const id=++viewSeq;
 viewTimer=setTimeout(async()=>{
  if(id!==viewSeq||fly||wheel||throwV||drag)return;
  const bb=bounds();
  if(!Object.keys(S.filters).length&&bb[0]<=0&&bb[1]<=0&&bb[2]>=1&&bb[3]>=1){applyView(globalView());return}
  try{const data=await api('viewport',{...scope(),bounds:bb});if(id===viewSeq)applyView(data)}catch(e){if(id===viewSeq)fail(e)}
 },44);
}
function globalView(){return {cells:S.m.cells,rows:S.m.rows,summary:S.m.summary,groups:Object.fromEntries(Object.entries(S.m.summary).map(([k,v])=>[k,v.length]))}}
function applyView(v){
 S.view=v;const g=v.groups;
 el('count').textContent=fmt(v.cells);
 el('viewTitle').textContent='Cells in view';
 const detail=[];
 const activeKey=S.by in S.m.fields?S.by:S.m.default,seen=new Set();
 if(g[activeKey]!=null){const nm=S.m.fields[activeKey].name.toLowerCase();seen.add(nm);detail.push(`${fmt(g[activeKey])} ${nm} groups`)}
 for(const k of Object.keys(S.m.fields)){
  const nm=S.m.fields[k].name.toLowerCase();
  if(k!==activeKey&&!seen.has(nm)&&g[k]>1&&detail.length<2){seen.add(nm);detail.push(`${fmt(g[k])} ${nm}`)}
 }
 el('details').textContent=detail.join(' · ')||(v.rows?'':'No cells here');
 legend();assistant?.context();maskDirty=true;repaint();
}

function paintOverlay(moving,t){
 const {width:w,height:h,cam}=S;ctx.clearRect(0,0,w,h);
 const gap=115*2**(Math.log2(zoom())%1),[ax,ay]=screen(.5,.5);
 ctx.lineWidth=.7;ctx.strokeStyle='rgba(130,166,242,.115)';ctx.beginPath();
 for(let x=(ax%gap+gap)%gap;x<w;x+=gap)for(let y=(ay%gap+gap)%gap;y<h;y+=gap){ctx.moveTo(x-2.5,y);ctx.lineTo(x+2.5,y);ctx.moveTo(x,y-2.5);ctx.lineTo(x,y+2.5)}ctx.stroke();
 if(w>720&&zoom()<1.7){
  ctx.save();ctx.globalAlpha=Math.min(1,Math.max(0,(1.7-zoom())*1.45));
  for(const f of [.47,.493,.62]){ctx.beginPath();ctx.strokeStyle=`rgba(133,166,233,${f===.493?.09:.06})`;ctx.arc(ax,ay,cam.s*f,0,2*Math.PI);ctx.stroke()}
  ctx.beginPath();ctx.strokeStyle='rgba(148,178,237,.25)';
  for(let i=0;i<180;i++){const a=i*Math.PI/90,r=cam.s*.493,d=i%5?3:6;ctx.moveTo(ax+r*Math.cos(a),ay+r*Math.sin(a));ctx.lineTo(ax+(r+d)*Math.cos(a),ay+(r+d)*Math.sin(a))}ctx.stroke();ctx.restore();
 }
 const contour=(poly,color)=>{
  if(!poly?.length)return;ctx.beginPath();for(const p of poly)ctx.lineTo(...screen(...p));ctx.closePath();ctx.lineWidth=1.5;ctx.strokeStyle=color;ctx.fillStyle=color+'1a';ctx.fill();ctx.stroke();
 };
 S.ab.forEach((a,i)=>contour(a?.poly,i?'#ffbf83':'#8fdffc'));
 if(selectionDraft)contour(selectionDraft,S.active?'#ffbf83':'#8fdffc');
 if(S.mark){
  const [x,y]=screen(S.mark.x,S.mark.y);ctx.save();
  research?.paint(ctx,x,y,w,h,moving);
  const label=S.mark.label||cellLabel(S.mark),more=S.mark.label?null:`Row ${fmt(S.mark.row)}`;
  const title=label.length>24?label.slice(0,23)+'…':label;
  ctx.font=`600 ${w<550?13:15}px Inter, sans-serif`;
  const ww=Math.ceil(Math.max(ctx.measureText(title).width,more?ctx.measureText(more).width:0))+24,hh=more?52:36;
  const faces=[[1,-1],[-1,-1],[1,1],[-1,1],[0,-1],[0,1]];
  const placements=[];
  for(const [dx,dy] of faces){
   const left=clamp(x+dx*40-(1-dx)*ww/2,8,w-ww-8),y0=y+dy*(hh/2+26),rect={x:left,y:y0-hh/2,w:ww,h:hh};
   if(!fits(rect,obstacles))continue;
   let cost=0;
   for(const p of S.links){const [u,v]=screen(p.x,p.y);if(inRect(rect,{x:u-12,y:v-12,w:24,h:24},3))cost+=p.order<=6?3:1}
   placements.push({dx,dy,box:[left,rect.y,ww,hh],x0:clamp(x,left+9,left+ww-9),y0:y0-dy*hh/2,cost});
  }
  const place=placements.sort((a,b)=>a.cost-b.cost)[0];
  S.markBox=null;
  if(x>=0&&x<=w&&y>=0&&y<=h){
   ctx.beginPath();ctx.arc(x,y,11,0,Math.PI*2);
   if(place){ctx.moveTo(x+place.dx*8,y+place.dy*8);ctx.lineTo(place.x0,place.y0)}
   for(let i=0;i<4;i++){let a=i*Math.PI*.5;ctx.moveTo(x+14*Math.cos(a),y+14*Math.sin(a));ctx.lineTo(x+20*Math.cos(a),y+20*Math.sin(a))}
   ctx.strokeStyle='#050a17';ctx.lineWidth=4.4;ctx.stroke();ctx.strokeStyle='#f3f8ff';ctx.lineWidth=1.6;ctx.stroke();
   if(place){
    const {box}=place;
    ctx.beginPath();ctx.roundRect(...box,9);ctx.fillStyle='#090f20f5';ctx.fill();ctx.lineWidth=1;ctx.strokeStyle='#a9cfffaf';ctx.stroke();
    ctx.fillStyle='#fff';ctx.fillText(title,box[0]+12,box[1]+22);if(more){ctx.font='500 12px Inter, sans-serif';ctx.fillStyle='#b9c8e5';ctx.fillText(more,box[0]+12,box[1]+40)}
    S.markBox={x:box[0],y:box[1],w:box[2],h:box[3]};
   }
  }
  ctx.restore();
 }
 if(moving&&t-lastLayout<=135)translateLabels();else{drawLabels();lastLayout=t}
}

const measuredLabel=s=>s&&!['other','unknown','unassigned','unlabeled','nan','na'].includes(String(s).trim().toLowerCase());
function labelSizes(list,field,key,macro){
 if(measured?.list===list&&measured.macro===macro&&measured.key===key)return measured.sizes;
 const holder=document.createElement('div');holder.style.visibility='hidden';holder.inert=true;
 const sizes=[];
 for(const c of list.slice(0,48)){
  const raw=field.names[c.id],text=pretty(raw);
  if(!measuredLabel(raw))continue;
  const b=document.createElement('button'),span=document.createElement('span');
  if(macro)b.className='macro';
  span.textContent=text;b.append(span);holder.append(b);sizes.push({c,raw,text,button:b});
 }
 el('labels').append(holder);
 for(const item of sizes){const rect=item.button.getBoundingClientRect();item.w=rect.width;item.h=rect.height}
 holder.remove();measured={list,macro,key,sizes};return sizes;
}
document.fonts.ready.then(()=>{measured=null;maskDirty=true;repaint()});
function inRect(a,b,g=8){return a.x<b.x+b.w+g&&b.x<a.x+a.w+g&&a.y<b.y+b.h+g&&b.y<a.y+a.h+g}
let obstacles=[],labelKey='';
const hud=['brand','actions','layoutDock','telemetry','legend','tools','zoom','bottom','selectionBtn','drawer','popup','message','tip'].map(el);
const maskObserver=new ResizeObserver(()=>{maskDirty=true;repaint()});
for(const part of hud)maskObserver.observe(part);
const obstacleRects=except=>hud.filter(e=>e!==except).map(e=>e.getBoundingClientRect()).filter(r=>r.width&&r.height).map(r=>({x:r.x,y:r.y,w:r.width,h:r.height}));
function reserveOverlay(){maskDirty=true;repaint();if(S.view&&S.labels){obstacles=obstacleRects();translateLabels()}}
function occupied(){
 const boxes=[...obstacles];
 if(S.mark){
  const [x,y]=screen(S.mark.x,S.mark.y);boxes.push({x:x-20,y:y-20,w:40,h:40});if(S.markBox)boxes.push(S.markBox);
  for(const p of S.links.slice(0,6)){let [u,v]=screen(p.x,p.y);boxes.push({x:u-12,y:v-12,w:24,h:24})}
 }
 return boxes;
}
function placeLabel(x,y,w,h,left){return {x:x+11*(left?1:-1)-(left?w:0),y:y-h/2,w,h,left}}
function fits(r,boxes){return r.x>=8&&r.x+r.w<=S.width-8&&r.y>=8&&r.y+r.h<=S.height-8&&!boxes.some(b=>inRect(r,b))}
function translateLabels(){
 const boxes=occupied();
 for(const b of el('labels').children){
  const [x,y]=screen(b.mapX,b.mapY),r=placeLabel(x,y,b.box.w,b.box.h,b.box.left);
  const show=fits(r,boxes);
  b.toggleAttribute('hidden',!show);
  if(show){b.style.transform=`translate3d(${r.x.toFixed(2)}px,${r.y.toFixed(2)}px,0)`;boxes.push(r)}
 }
}
function drawLabels(){
 const host=el('labels'),{m,view,width:w}=S;
 if(!S.labels||!view||zoom()>155||!view.rows){if(host.childElementCount)host.replaceChildren();labelKey='';return}
 const macro=zoom()<1.9,key=m.fields.cluster?'cluster':(S.by in m.fields?S.by:m.default);
 const field=m.fields[key],candidates=view.summary[key]||m.summary[key]||[];
 const list=[],boxes=occupied(),cap=w<550?4:w<860?6:macro?7:9;
 for(const {c,text,raw,w:bw,h:bh,button} of labelSizes(candidates,field,key,macro)){
  if(text===S.mark?.label||raw===S.mark?.attrs?.[key])continue;
  const [x,y]=screen(c.x,c.y);
  const box=[false,true].map(left=>placeLabel(x,y,bw,bh,left)).find(r=>fits(r,boxes));
  if(!box)continue;
  boxes.push(box);list.push({c,box,text,button});if(list.length>=cap)break;
 }
 const update=`${m.rev}|${macro}|${key}|${S.by}|${S.layer?.name||''}|${list.map(i=>i.c.id+(i.box.left?'L':'')).join('.')}`;
 if(labelKey!==update){
  host.replaceChildren(...list.map(({c,box,text,button:b})=>{
   b.style.setProperty('--dot',!S.layer&&key===S.by?field.colors[c.id]:'#d3e3ff');
   b.style.flexDirection=box.left?'row-reverse':'';
   b.title=`Fly to ${text}`;b.onclick=()=>flyGroup(key,c.id,true);return b;
  }));labelKey=update;
 }
 list.forEach(({c,box},i)=>{const b=host.children[i];b.mapX=c.x;b.mapY=c.y;b.box=box});translateLabels();
}

const pointers=new Map();let pinch=null;
function setTool(tool){S.tool=tool;controls.dataset.tool=tool;$$('[data-tool]').filter(b=>b.tagName==='BUTTON').forEach(b=>b.setAttribute('aria-pressed',b.dataset.tool===tool));el('labels').classList.toggle('silent',tool!=='pan');hideTip()}
function hideTip(){clearTimeout(hoverTimer);pickSeq++;el('tip').hidden=true;controls.classList.remove('hovercell')}
function handleHover(x,y){
 hideTip();if(!S.m||S.tool!=='pan'||fly||wheel||throwV||zoom()<4)return;let seq=pickSeq;
 hoverTimer=setTimeout(async()=>{
  try{const pt=await pick(x,y,8);if(seq!==pickSeq||!pt.found)return;
   const box=el('tip');box.hidden=false;controls.classList.add('hovercell');
   box.innerHTML=`<b>${esc(cellLabel(pt))}</b><div>${esc(cellBrief(pt))}</div>`;
   const w=box.offsetWidth,h=box.offsetHeight,masks=obstacleRects(box);
   const place=[[15,14],[-w-15,14],[15,-h-14],[-w-15,-h-14]].map(([dx,dy])=>({x:x+dx,y:y+dy,w,h})).find(r=>fits(r,masks));
   if(!place){hideTip();return}
   box.style.left=place.x+'px';box.style.top=place.y+'px';reserveOverlay();
  }catch(e){if(seq===pickSeq)fail(e)}
 },105);
}
function pick(px,py,r){let [x,y]=world(px,py);return api('inspect',{...scope(),x,y,radius:Math.min(.1,r/S.cam.s)})}
function pcoord(e){const r=controls.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]}
function boxPoly(p,q){return [p,[q[0],p[1]],q,[p[0],q[1]]]}

controls.addEventListener('pointerdown',e=>{
 if(!S.m||e.button!==0)return;
 hideTip();wheel=null;fly=null;throwV=null;const [x,y]=pcoord(e);pointers.set(e.pointerId,[x,y]);controls.setPointerCapture(e.pointerId);
 if(pointers.size===2){const [[a,b],[u,v]]=[...pointers.values()];pinch={d:Math.hypot(u-a,v-b),s:S.cam.s,anchor:world((a+u)/2,(b+v)/2)};drag=null;selectionDraft=null;return}
 const tool=e.shiftKey?'lasso':S.tool;drag={tool,x,y,px:x,py:y,dx:0,dy:0,c:{...S.cam},t:performance.now(),moved:false};
 if(tool==='pan')controls.classList.add('drag');else selectionDraft=[world(x,y)];
});
controls.addEventListener('pointermove',e=>{
 const [x,y]=pcoord(e);if(pointers.has(e.pointerId))pointers.set(e.pointerId,[x,y]);
 if(pinch&&pointers.size>=2){const [[a,b],[u,v]]=[...pointers.values()];let s=clamp(pinch.s*Math.hypot(u-a,v-b)/Math.max(.01,pinch.d),.55*S.fit,256*16384);
  S.cam=lockCam({s,x:pinch.anchor[0]-((a+u)-S.width)/(2*s),y:pinch.anchor[1]-((b+v)-S.height)/(2*s)});repaint();return}
 if(!drag){if(e.pointerType!=='touch')handleHover(x,y);return}
 let d=drag,dt=Math.max(1,performance.now()-d.t);if(Math.hypot(x-d.x,y-d.y)>3)d.moved=true;
 if(d.tool==='pan'){
  S.cam=lockCam({...d.c,x:d.c.x-(x-d.x)/d.c.s,y:d.c.y-(y-d.y)/d.c.s});
  d.dx=d.dx*.4+.6*(x-d.px)/dt;d.dy=d.dy*.4+.6*(y-d.py)/dt;
 }else if(d.tool==='box')selectionDraft=boxPoly(world(d.x,d.y),world(x,y));
 else if(Math.hypot(x-d.px,y-d.py)>=1&&selectionDraft.length<2048)selectionDraft.push(world(x,y));
 d.px=x;d.py=y;d.t=performance.now();repaint();
});
function endPointer(e){
 pointers.delete(e.pointerId);if(pointers.size<2)pinch=null;
 let d=drag;drag=null;controls.classList.remove('drag');if(!d){scheduleView();return}
 if(e.type==='pointercancel'){selectionDraft=null;repaint();scheduleView();return}
 if(d.tool==='pan'){
  if(!d.moved){const id=++pickSeq;pick(d.x,d.y,10).then(pt=>{
   if(id!==pickSeq)return;if(pt.found)openCell(pt);else{unpin();if(S.mode==='cell')closeDrawer();repaint()}
  }).catch(fail)}else if(!reduced&&performance.now()-d.t<60&&Math.hypot(d.dx,d.dy)>.05)throwV={dx:d.dx,dy:d.dy,t:performance.now()};
 }else{
  const poly=selectionDraft;selectionDraft=null;
  if(d.moved&&poly?.length>2)selectRegion({polygon:poly},poly);else notice('Drag around the cells you want to select.');
 }
 scheduleView();repaint();
}
controls.addEventListener('pointerup',endPointer);controls.addEventListener('pointercancel',endPointer);controls.addEventListener('pointerleave',hideTip);
el('sky').addEventListener('wheel',e=>{if(!S.m)return;e.preventDefault();if(drag)return;let dy=e.deltaY*(e.deltaMode===1?16:e.deltaMode===2?S.height:1);
 const [x,y]=pcoord(e);const fine=e.ctrlKey||(!e.deltaMode&&Math.abs(dy)<24);
 magnify(Math.exp(-clamp(dy*(e.ctrlKey?.013:.0024),-.73,.73)),x,y,fine?18:e.deltaMode?55:34);
},{passive:false});
controls.addEventListener('dblclick',e=>{pickSeq++;closeDrawer();magnify(2.8,...pcoord(e),70)});
$$('#tools [data-tool]').forEach(b=>b.onclick=()=>setTool(b.dataset.tool));
el('fitBtn').onclick=el('level').onclick=home;el('plus').onclick=()=>magnify(2);el('minus').onclick=()=>magnify(.5);
el('labelsBtn').onclick=()=>{S.labels=!S.labels;el('labelsBtn').setAttribute('aria-pressed',S.labels);repaint()};

const menu=el('popup'),drawer=el('drawer'),body=el('drawerContent'),foot=el('drawerFoot');let anchor=null;
function closeMenu(){if(anchor){anchor.setAttribute('aria-expanded',false);maskDirty=true;repaint()}menu.hidden=true;menu.replaceChildren();anchor=null}
function positionMenu(){
 if(!anchor||menu.hidden)return;
 let r=anchor.getBoundingClientRect(),bottom=r.top>innerHeight*.52;
 menu.style.left=clamp(r.left+(r.left>innerWidth*.65?r.width-menu.offsetWidth:anchor===el('flightsBtn')?(r.width-menu.offsetWidth)*.5:0),12,innerWidth-menu.offsetWidth-12)+'px';
 menu.style.top=clamp(bottom?r.top-menu.offsetHeight-10:r.bottom+10,12,innerHeight-menu.offsetHeight-12)+'px';
 reserveOverlay();
}
function pop(btn,html,wide=false,force=false){
 if(!force&&anchor===btn&&!menu.hidden){closeMenu();return false}
 closeMenu();anchor=btn;btn.setAttribute('aria-expanded',true);menu.className='glass'+(wide?' wide':'');menu.innerHTML=html;menu.hidden=false;menu.scrollTop=0;positionMenu();return true;
}
document.addEventListener('pointerdown',e=>{if(!menu.hidden&&!menu.contains(e.target)&&!anchor?.contains(e.target))closeMenu()},{capture:true});
window.addEventListener('resize',positionMenu);
function panel(mode,title,glyph,content='',btm=''){
 closeMenu();S.mode=mode;drawer.hidden=false;el('observatory').classList.add('panel-open');
 el('jarvisBtn').setAttribute('aria-expanded',mode==='jarvis');el('genesBtn').setAttribute('aria-expanded',mode==='genes');
 el('drawerTitle').innerHTML=`${icon(glyph)}<span>${esc(title)}</span>`;
 body.innerHTML=content;foot.innerHTML=btm;body.scrollTop=0;maskDirty=true;repaint();
}
function closeDrawer(){S.mode='';drawer.hidden=true;el('observatory').classList.remove('panel-open');el('jarvisBtn').setAttribute('aria-expanded',false);el('genesBtn').setAttribute('aria-expanded',false);maskDirty=true;repaint()}
el('closeDrawer').onclick=closeDrawer;

function setMapTiles(){
 el('field').dataset.state='streaming';
 renderer.set(S.m,S.by,S.filters,S.layer?.token||'');
 el('tip').hidden=true;scheduleView();repaint();
}
function clearEdits(){S.focus='view';S.ab=[null,null];S.active=0;S.mark=null;S.cell=null;S.links=[];S.flight=null;S.layer=null;S.filters={};S.view=null;S.mode='';selectionDraft=null;syncSelection();setTool('pan')}

const rowRevision=m=>m.row_rev||m.rev;
const layoutCache=new Map();
function resultRows(points,answer){
 const keep=p=>{if(Number.isInteger(p?.row))points.add(p)};
 if(answer){keep(answer.anchor);answer.hits?.forEach(keep)}
 return keep;
}
function displayRows(){
 const points=new Set(),entries=new Set([...Object.values(S.results),S.latest,S.displayed]);
 const keep=resultRows(points);
 keep(S.cell);keep(S.mark);keep(S.mark?.origin);S.links.forEach(keep);
 for(const e of entries){
  if(!e||e.rev!==S.m.rev||e.kind==='subcluster'){entries.delete(e);continue}
  if(e.result?.target?.rev===S.m.rev)resultRows(points,e.result);
 }
 return {points,entries};
}
async function positions(m,points,slots=[]){
 const rows=[...new Set(Array.from(points,p=>p.row))];
 const selections=slots.map(s=>({selection:s.selection,by:s.by||S.by}));
 if(!rows.length&&!selections.length)return null;
 const data=await requestJSON('/layout/state',{atlas:m.id,rev:m.rev,rows,selections});
 if(data.rev!==m.rev)throw Error('Layout mismatch.');
 return data;
}
function updatePositions(m,before,points,entries,data){
 const pins=[];
 for(const e of entries){
  const a=e.result,q=e.options||{};
  if(a?.target?.rev!==before||!a.anchor)continue;
  const origin=q.selection?data?.selections[q.selection]?.anchor:null;
  if(origin)pins.push([a.anchor,origin]);
 }
 for(const p of points)[p.x,p.y]=data.positions[p.row];
 for(const e of entries){e.rev=m.rev;if(e.options)e.options.rev=m.rev;if(e.result?.target?.rev===before)e.result.target.rev=m.rev}
 for(const [a,p] of pins)Object.assign(a,p);
}
function selectionAt(s,m,data){
 const p=data.selections[s.selection];
 Object.assign(s,p,{poly:s.drawnOn===m.rev?s.originalPoly:null});
}
function liveDownloads(m){
 for(const a of drawer.querySelectorAll('a[download]')){
  const url=new URL(a.href);
  if(url.pathname.startsWith('/labels/'))url.searchParams.set('rev',m.rev);
  else if(url.pathname.startsWith('/export/'))url.pathname=`/export/${m.id}/${m.rev}/${url.pathname.split('/').at(-1)}`;
  else continue;
  a.href=url.href;
 }
}
async function switchLayout(layout){
 const before=S.m,target=S.layouts?.[before.id]?.find(o=>o.id===layout);
 if(!target)return;
 const seq=++loadSeq;closeMenu();dock.busy();
 if(target.rev===before.rev)return;
 dock.busy(layout);el('message').hidden=true;
 const alive=()=>loadSeq===seq&&S.m===before;
 const [A,B]=S.ab,cell=S.cell,mark=S.mark,links=S.links,latest=S.latest;
 const {points,entries}=displayRows();
 try{
  const [m,data]=await Promise.all([
   layoutCache.get(target.rev)||api('atlas',{atlas:before.id,rev:target.rev,layout}),
   positions({id:before.id,rev:target.rev},points,S.ab.filter(Boolean))
  ]);
  if(!alive())return;
  if(m.id!==before.id||m.rev!==target.rev||rowRevision(m)!==rowRevision(before))throw Error('Atlas changed.');
  layoutCache.set(m.rev,m);
  if(A!==S.ab[0]||B!==S.ab[1]||S.cell!==cell||S.mark!==mark||S.links!==links||S.latest!==latest)return switchLayout(layout);
  const oldMark=mark&&[mark.x,mark.y],oldCam={...S.cam};
  updatePositions(m,before.rev,points,entries,data);
  pickSeq++;viewSeq++;nearbySeq++;hideTip();wheel=null;fly=null;throwV=null;selectionDraft=null;
  S.m=m;
  for(const s of S.ab)if(s)selectionAt(s,m,data);
  if(mark?.origin){mark.x=mark.origin.x;mark.y=mark.origin.y}
  if(mark?.selection)S.mark=null;
  if(!S.mark&&['A','B'].includes(S.focus)){
   const s=S.ab[S.active];
   if(s&&s.drawnOn!==m.rev)S.mark={...s.anchor,label:`Selection ${S.focus} · ${short(s.cells)}`,selection:s.selection};
  }
  S.cam={x:.5,y:.5,s:S.fit};
  if(S.mark&&oldMark&&oldCam.s>S.fit*1.01)S.cam=lockCam({x:S.mark.x+oldCam.x-oldMark[0],y:S.mark.y+oldCam.y-oldMark[1],s:oldCam.s});
  dock.sync();setMapTiles();syncSelection();liveDownloads(m);
  if(!Object.keys(S.filters).length&&zoom()===1)applyView(globalView());
  else{S.view=null;el('labels').replaceChildren();labelKey='';legend();scheduleView()}
  if(S.mode==='about')el('infoBtn').click();
  if(S.links[0]?.order&&S.mark)research.frame();
  if(S.mode==='cell'&&S.cell&&!S.links.length&&!el('researchResult')?.hasChildNodes())neighbors(S.cell);
  assistant.context();repaint();
 }catch(e){if(seq===loadSeq)fail(e)}finally{if(seq===loadSeq)dock.busy()}
}

async function loadMap(key,opts={}){
 const id=++loadSeq;el('layoutDock').hidden=true;closeMenu();if(!opts.keep)closeDrawer();hideTip();wheel=null;fly=null;throwV=null;el('message').hidden=true;el('load').hidden=false;viewSeq++;
 try{
  const m=await api('atlas',{atlas:key,layout:opts.layout,rev:opts.rev});if(loadSeq!==id)return;
  const keepMode=S.mode;clearEdits();if(opts.keep)S.mode=keepMode;
  S.m=m;
  const spaces=m.capabilities?.spaces||[];
  const spaceKeys=m.capabilities?.space_keys||{},findSpace=v=>v&&(spaces.includes(v)?v:spaces.find(k=>spaceKeys[k]===v));
  S.space=findSpace(opts.space)||findSpace(S.defaults.space)||spaces[0]||'';
  S.results={};S.latest=null;S.displayed=null;
  if(!m.source)layoutCache.set(m.rev,m);
  if(!opts.portal)S.history=[];
  el('backMap').hidden=!S.history.length;
  el('genesBtn').hidden=!can('expression');
  el('flightsBtn').hidden=!(S.tours?.[m.id]?.length);
  S.by=opts.by&&m.fields[opts.by]?opts.by:m.default;
  el('mapName').textContent=m.name;
  el('mapBtn').querySelector('i:last-child').hidden=S.maps.length<2;
  dock.sync();S.cam={x:.5,y:.5,s:S.fit};applyView(globalView());setMapTiles();
  document.title=`${m.name} · Orrery`;
  if(opts.then)opts.then();
 }catch(e){if(loadSeq===id){el('load').hidden=true;if(S.m)dock.sync();fail(e)}}
}

function colorBy(k){if(!S.m.fields[k])return;closeMenu();S.by=k;S.layer=null;legend();setMapTiles()}
function numericColor(key){const info=S.m.numeric?.[key];if(!info)return;closeMenu();S.by=key;S.layer=info;legend();setMapTiles()}
function setFilters(f){S.filters=f;unpin();if(S.mode==='cell')closeDrawer();legend();setMapTiles()}
function only(k,id){const f={...S.filters};if(f[k]?.length===1&&f[k][0]===id)delete f[k];else f[k]=[id];setFilters(f)}
function swatch(c){return `<i class="swatch" style="--dot:${c}"></i>`}

function legend(){
 const m=S.m,f=m.fields[S.by],v=S.view,box=el('legendRows'),btn=el('allLegend');if(!m||!v)return;
 el('layerName').textContent=S.layer?.name||f?.name||'Color by';
 el('layerBtn').title=`Color by ${el('layerName').textContent.toLowerCase()}`;
 const data=(v.summary[S.by]||[]),num=innerWidth<=900?4:innerHeight<700?5:7;
 if(S.layer?.kind==='categorical'){
  box.innerHTML=`<div class="caption">${fmt(S.layer.cells)} analyzed · gray outside selection</div>`+S.layer.groups.slice(0,num).map(g=>`<div class="legendRow prediction">${swatch(g.color)}<span class="term">${esc(pretty(g.label))}</span><small>${pct(g.n,S.layer.cells)}</small></div>`).join('');
  btn.hidden=false;btn.textContent='Reset color';btn.onclick=()=>colorBy(m.default);
 }else if(S.layer){
  const l=S.layer;box.innerHTML=`${l.expressing!=null?`<div class="caption">${fmt(l.expressing)} expressing cells</div>`:''}<div class="gradient" style="background:linear-gradient(90deg,${l.stops.join(',')})"></div><div class="between caption"><span>${Number(l.min.toPrecision(4))}</span><span>${Number(l.max.toPrecision(4))}</span></div>`;
  btn.hidden=false;btn.textContent='Reset color';btn.onclick=()=>colorBy(m.default);
 }else{
  box.innerHTML=data.slice(0,num).map(r=>`<button class="legendRow" aria-label="Isolate ${esc(pretty(f.names[r.id]))}" data-group="${r.id}" title="${esc(pretty(f.names[r.id]))} · ${fmt(r.count)} · Click to isolate">${swatch(f.colors[r.id])}<span class="term">${esc(pretty(f.names[r.id]))}</span><small title="Share of cells in view">${pct(r.count,v.cells)}</small></button>`).join('');
  if(!v.rows)box.innerHTML='<div class="caption">No cells in view</div>';
  box.querySelectorAll('button').forEach(b=>b.onclick=()=>only(S.by,+b.dataset.group));
  const total=m.summary[S.by]?.length||0;btn.hidden=total<=num&&v.rows>0;
  btn.innerHTML=v.rows?`<span>View all ${fmt(total)}</span>${icon('right')}`:'Fit map';btn.onclick=()=>v.rows?showFilters(S.by):home();
 }
 const chips=el('filterTags');chips.innerHTML=Object.entries(S.filters).map(([k,ids])=>`<button data-remove="${k}" class="tag"><span>${esc(ids.length===1?pretty(m.fields[k].names[ids[0]]):`${ids.length} · ${m.fields[k].name}`)}</span>${icon('close')}</button>`).join('');
 chips.querySelectorAll('button').forEach(b=>b.onclick=()=>{let f={...S.filters};delete f[b.dataset.remove];setFilters(f)});
 maskDirty=true;
}

el('mapBtn').onclick=()=>{
 if(S.maps.length<2){el('infoBtn').click();return}
 const items=S.maps.map(m=>`<button class="item" data-map="${esc(m.id)}" aria-selected="${S.m.id===m.id}"><span class="cardGlyph">${icon('orbit')}</span><span class="copy"><strong>${esc(m.name)}</strong><small>${fmt(m.cells)} cells</small></span>${S.m.id===m.id?icon('check'):''}</button>`).join('');
 if(pop(el('mapBtn'),'<div class="menuTitle">Loaded atlases</div>'+items))menu.querySelectorAll('[data-map]').forEach(b=>b.onclick=()=>loadMap(b.dataset.map));
};

el('layerBtn').onclick=()=>{
 const fields=S.m.fields,keys=Object.keys(fields);
 const entry=(k,value,detail)=>`<button class="item" data-layer="${esc(k)}" aria-selected="${S.by===k&&!S.layer?.token}"><span class="copy">${esc(value.name)}</span><span class="end">${esc(detail)}</span>${S.by===k&&!S.layer?.token?icon('check'):''}</button>`;
 const numeric=Object.entries(S.m.numeric||{});
 const extra=(numeric.length?'<div class="menuTitle">Numeric metadata</div>'+numeric.map(([k,v])=>entry(k,v,`${Number(v.min.toPrecision(3))} – ${Number(v.max.toPrecision(3))}`)).join(''):'')+
  (can('expression')?`<div class="menuTitle">Expression</div><button class="item" id="geneLayer">${icon('dna')}<span class="copy">Gene or gene set</span>${icon('right')}</button>`:'');
 if(!pop(el('layerBtn'),'<div class="menuTitle">Color by</div>'+keys.map(k=>entry(k,fields[k],fmt(S.m.summary[k].length))).join('')+extra))return;
 menu.querySelectorAll('[data-layer]').forEach(b=>b.onclick=()=>{const k=b.dataset.layer;fields[k]?colorBy(k):numericColor(k)});
 if(el('geneLayer'))el('geneLayer').onclick=geneMenu;
};

function showFilters(key=S.by){
 if(!S.m.fields[key])key=S.m.default;
 let draft=structuredClone(S.filters);const m=S.m;
 panel('filters','Filter cells','filter',`<label class="overline" for="facet">Attribute</label><div class="tagRow"><select id="facet">${Object.entries(m.fields).map(([k,f])=>`<option value="${esc(k)}" ${k===key?'selected':''}>${esc(f.name)}</option>`).join('')}</select></div><input id="findFacet" autocomplete="off" placeholder="Find a category…" aria-label="Search categories"><div class="tagRow" id="draftTags"></div><div id="facetList"></div>`,
 '<div class="between"><button class="btn" id="resetFilter">Clear all</button><button class="btn primary" id="applyFilter">Apply filters</button></div>');
 function render(){
  const q=el('findFacet').value.toLowerCase(),f=m.fields[key];
  el('draftTags').innerHTML=Object.entries(draft).map(([k,v])=>`<button class="tag" data-remove="${esc(k)}">${esc(m.fields[k].name)} · ${v.length}${icon('close')}</button>`).join('');
  el('draftTags').querySelectorAll('button').forEach(b=>b.onclick=()=>{delete draft[b.dataset.remove];render()});
  const entries=m.summary[key].filter(c=>pretty(f.names[c.id]).toLowerCase().includes(q)||f.names[c.id].toLowerCase().includes(q));
  el('facetList').innerHTML=entries.map(c=>`<button class="item filterPick" role="checkbox" aria-checked="${!!draft[key]?.includes(c.id)}" data-id="${c.id}"><span class="status ${draft[key]?.includes(c.id)?'on':''}">${draft[key]?.includes(c.id)?icon('check'):''}</span>${swatch(f.colors[c.id])}<span class="copy">${esc(pretty(f.names[c.id]))}</span><span class="end">${fmt(c.count)}</span></button>`).join('')||'<div class="empty">No matching categories</div>';
  el('facetList').querySelectorAll('button').forEach(b=>b.onclick=()=>{
   const id=+b.dataset.id;let v=new Set(draft[key]||[]);v.has(id)?v.delete(id):v.add(id);
   if(!v.size)delete draft[key];else draft[key]=[...v];
   const st=body.scrollTop;render();body.scrollTop=st;el('facetList').querySelector(`[data-id="${id}"]`)?.focus({preventScroll:true});
  });
 }
 el('facet').onchange=e=>{key=e.target.value;el('findFacet').value='';render()};el('findFacet').oninput=render;
 el('resetFilter').onclick=()=>{draft={};render()};el('applyFilter').onclick=()=>{setFilters(draft);closeDrawer()};render();
}
el('filterBtn').onclick=()=>showFilters();

function findGroup(k,id){return S.m.summary[k]?.find(s=>s.id===id)}
function flyGroup(k,id,local=false){
 const p=local?S.view?.summary?.[k]?.find(v=>v.id===id)||findGroup(k,id):findGroup(k,id);if(!p)return;
 unpin();S.mark={...p,label:pretty(S.m.fields[k].names[id])};
 const z=clamp(.42/Math.max(.0001,p.sd),2.2,660);
 travel(p.x,p.y,local?Math.max(zoom()*2.4,z):z,820);
}
function searchHits(q){
 let query=String(q||'').toLowerCase().trim().replaceAll('_',' '),hits=[];
 for(const [k,f] of Object.entries(S.m.fields)){
  for(let p of S.m.summary[k]){
   let term=pretty(f.names[p.id]),t=term.toLowerCase(),raw=f.names[p.id].toLowerCase().replaceAll('_',' ');
   if(query&&!t.includes(query)&&!raw.includes(query))continue;
   hits.push({k,p,term,score:!query?1:t===query||raw===query?0:t.startsWith(query)?1:2});
  }
 }
 return hits.sort((a,b)=>a.score-b.score||(b.p.count-a.p.count));
}
function searchMenu(){
 if(!pop(el('searchBtn'),'<div class="pinTop"><input id="searchInput" autocomplete="off" placeholder="Search categories or clusters…" aria-label="Search map labels"></div><div id="hits"></div>',true))return;
 const input=el('searchInput');let at=0;
 function render(){
  const q=input.value,hits=searchHits(q).slice(0,12);at=0;
  const box=el('hits');
  box.innerHTML=`<div class="menuTitle">${q?'Fly to':'Largest groups'}</div>`+hits.map(({k,p,term},i)=>`<button class="item" data-at="${i}" aria-selected="${i===0}">${swatch(S.m.fields[k].colors[p.id])}<span class="copy"><strong>${esc(term)}</strong><small>${esc(S.m.fields[k].name)} · ${plural(p.count)}</small></span>${icon('arrow')}</button>`).join('');
  if(!hits.length)box.innerHTML='<div class="empty">No matching groups</div>';
  box.querySelectorAll('button').forEach(b=>b.onclick=()=>{let {k,p}=hits[+b.dataset.at];closeMenu();if(Object.keys(S.filters).length)setFilters({});flyGroup(k,p.id)});
  positionMenu();
 }
 input.oninput=render;
 input.onkeydown=e=>{
  const items=el('hits').querySelectorAll('button');if(!items.length)return;
  if(e.key==='Enter'){e.preventDefault();items[at].click()}
  if(['ArrowDown','ArrowUp'].includes(e.key)){e.preventDefault();items[at].setAttribute('aria-selected','false');at=clamp(at+(e.key==='ArrowDown'?1:-1),0,items.length-1);items[at].setAttribute('aria-selected','true');items[at].scrollIntoView({block:'nearest'})}
 };
 render();input.focus();
}
el('searchBtn').onclick=searchMenu;
el('genesBtn').onclick=()=>S.mode==='genes'?closeDrawer():geneMenu();

el('flightsBtn').onclick=()=>{
 const list=S.tours?.[S.m.id]||[];if(!list.length)return;
 if(pop(el('flightsBtn'),'<div class="menuTitle">Guided flights</div>'+list.map((f,i)=>`<button class="item" data-flight="${i}"><span class="cardGlyph">${icon(f.glyph||'orbit')}</span><span class="copy"><strong>${esc(pretty(f.name))}</strong><small>${esc(f.desc)}</small></span>${icon('arrow')}</button>`).join(''),true)){
  menu.querySelectorAll('[data-flight]').forEach(b=>b.onclick=()=>{
   const f=list[+b.dataset.flight];closeMenu();
   if(Object.keys(S.filters).length)setFilters({});
   if(f.by&&S.m.fields[f.by])colorBy(f.by);
   flyGroup(f.key,f.id);
   notice(`${pretty(f.name)} · ${fmt(f.count)} cells`);
  });
 }
};

function row(label,value){return `<div class="row"><label>${esc(label)}</label><strong>${esc(value)}</strong></div>`}
function cellLabel(pt){
 const a=pt.attrs||{};
 const primary=a[S.by]||a[S.m.default]||Object.values(a)[0];
 return pretty(primary||`Row ${fmt(pt.row)}`);
}
function cellBrief(pt){
 const a=pt.attrs||{},vals=[];
 for(const k of Object.keys(a)){const v=pretty(a[k]);if(v!==cellLabel(pt)&&vals.length<2)vals.push(v)}
 return vals.join(' · ')||`Row ${fmt(pt.row)}`;
}
function openCell(pt){
 S.focus='cell';S.cell=pt;S.mark=pt;S.links=[];hideTip();
 const meta=Object.entries(pt.attrs||{}).map(([k,v])=>row(S.m.fields[k]?.name||k,pretty(v))).join('');
 const nums=Object.entries(pt.numeric||{}).map(([k,v])=>row(S.m.numeric?.[k]?.name||k,v==null?'—':Number(v.toPrecision(4)))).join('');
 panel('cell','Cell details','cell',`<div class="overline">Row · ${fmt(pt.row)}</div><h2>${esc(cellLabel(pt))}</h2>
  <div class="caption">${esc(cellBrief(pt))}</div>
  <div class="actions"><button id="goCell" class="btn">${icon('focus')}Focus</button><button id="saveCell" class="btn">${icon('plus')}Select ${S.active?'B':'A'}</button></div>
  <details class="metadata" open><summary>Cell metadata</summary>${meta}${nums}</details>
  <div id="cellData"></div>`);
 el('goCell').onclick=()=>travel(pt.x,pt.y,Math.max(zoom(),120),760);
 el('saveCell').onclick=()=>selectRegion({row:pt.row},null);
 bindWorkbench(el('cellData'),{row:pt.row});repaint();
}

function syncSelection(){
 const a=el('selectionBtn');a.hidden=!S.ab.some(Boolean);
 a.querySelector('span').textContent=S.ab.map((v,i)=>v?`${i?'B':'A'} · ${short(v.cells)}`:'').filter(Boolean).join('  /  ');
 maskDirty=true;
}
async function selectRegion(q,poly,keep=false){
 const idx=S.active,slots=S.ab,{rev,by}=scope();el('message').hidden=true;setTool('pan');
 try{
  const s=await api('select',{...scope(),...q});if(slots!==S.ab)return;
  if(s.empty){notice(s.message);repaint();return}
  const saved={...s,poly,originalPoly:poly,drawnOn:rev,by};
  while(rev!==S.m.rev){
   const m=S.m,data=await positions(m,[],[saved]);if(slots!==S.ab)return;
   if(m===S.m){selectionAt(saved,m,data);break}
  }
  S.ab[idx]=saved;S.active=idx;S.focus=idx?'B':'A';S.mark=null;S.links=[];S.cell=null;syncSelection();
  if(!keep)showSelection();repaint();return s;
 }catch(e){fail(e)}
}
function distribution(s,k,n=8){
 const f=S.m.fields[k];if(!f)return '';
 return (s.summary[k]||[]).slice(0,n).map(p=>`<button class="item" data-target="${esc(k)}:${p.id}">${swatch(f.colors[p.id])}<span class="copy">${esc(pretty(f.names[p.id]))}</span><span class="end">${fmt(p.count)} · ${pct(p.count,s.cells)}</span></button>`).join('');
}
function showSelection(){
 if(!S.ab[S.active])S.active=1-S.active;
 const idx=S.active,s=S.ab[idx];if(!s){closeDrawer();return}S.focus=idx?'B':'A';
 const f=S.by in s.summary?S.by:S.m.default in s.summary?S.m.default:Object.keys(s.summary)[0];
 panel('selection','Selection','lasso',`<div class="actions" style="margin:0 0 14px">${S.ab.map((v,i)=>`<button class="btn ${idx===i?'primary':''}" data-slot="${i}">${v?(i?'B':'A')+' · '+short(v.cells):'Draw '+(i?'B':'A')}</button>`).join('')}</div>
  <div class="reading">${fmt(s.cells)}</div><div class="caption">Selected cells</div>
  <div class="actions"><button id="selectFit" class="btn">${icon('focus')}Focus</button><button id="selectClear" class="btn">${icon('close')}Clear ${idx?'B':'A'}</button></div>
  <div id="selectionTools"></div>
  ${S.ab.every(Boolean)?'':`<h3>${esc(S.m.fields[f].name)}</h3>${distribution(s,f)}`}`);
 bindWorkbench(el('selectionTools'),{selection:s.selection});
 if(S.ab.every(Boolean))runOp('compare').catch(fail);
 body.querySelectorAll('[data-slot]').forEach(b=>b.onclick=()=>{
  S.active=+b.dataset.slot;if(S.ab[S.active])showSelection();else{closeDrawer();setTool('lasso');notice(`Draw selection ${S.active?'B':'A'} on the map.`)}
 });
 body.querySelectorAll('[data-target]').forEach(b=>b.onclick=()=>{let [k,id]=b.dataset.target.split(':');let p=s.summary[k].find(q=>q.id===+id);travel(p.x,p.y,clamp(.38/Math.max(.0001,p.sd),2,1500))});
 el('selectClear').onclick=()=>{S.ab[idx]=null;S.active=S.ab[0]?0:S.ab[1]?1:0;syncSelection();if(S.ab.some(Boolean))showSelection();else{S.focus='view';closeDrawer()}repaint()};
 el('selectFit').onclick=()=>{
  if(s.poly){let x=s.poly.map(p=>p[0]),y=s.poly.map(p=>p[1]),x0=Math.min(...x),x1=Math.max(...x),y0=Math.min(...y),y1=Math.max(...y);travel((x0+x1)/2,(y0+y1)/2,.74/Math.max(.0001,x1-x0,y1-y0))}
  else if(s.bounds&&s.rows>1){const [x,y,u,v]=s.bounds;travel((x+u)/2,(y+v)/2,.74/Math.max(.0001,u-x,v-y))}
  else{const p=s.summary[f][0];travel(p.x,p.y,120)}
 };
}
el('selectionBtn').onclick=showSelection;

el('infoBtn').onclick=()=>{
 const m=S.m,p=m.provenance||{},dimensions=m.capabilities?.dimensions||{},space=analysisSpace();
 const layout=S.layouts?.[m.id]?.find(o=>o.rev===m.rev)?.name||p.method||'2D layout';
 panel('about','About this atlas','info',`<div class="overline">Orrery Observatory</div><h2>${esc(m.name)}</h2>
  <p>${esc(p.description||'Every cell contributes to its local density with zero subsampling.')}</p>
  ${row('Cells',fmt(m.cells))}${row('2D layout',layout)}
  ${space&&dimensions[space]?row('Analysis space',`${spaceLabel(space)} · ${fmt(dimensions[space])}D`):''}
  ${row('Categorical attributes',fmt(Object.keys(m.fields).length))}
  ${Object.keys(m.numeric||{}).length?row('Numeric attributes',fmt(Object.keys(m.numeric).length)):''}
  <h3>Reading the light</h3><p>Every cell contributes to its local density. Brighter regions contain more cells; colors blend where populations overlap. Zoom in to resolve individual cells.</p>
  <h3>Source</h3><p class="caption">${esc(p.source||'Local AnnData')}</p>${p.sha256?`<div class="caption mono">SHA-256 · ${esc(p.sha256.slice(0,24))}…</div>`:''}
  <h3>Controls</h3>${row('Pan','Drag · V')}${row('Zoom','Wheel · Pinch · + / −')}${row('Lasso','L · Shift-drag')}${row('Box','B')}${row('Fit map','0')}${row('Search','/')}${can('expression')?row('Genes','G'):''}${row('Jarvis','⌘ K')}`);
};
el('jarvisBtn').onclick=()=>S.mode==='jarvis'?closeDrawer():assistant.open();

document.addEventListener('keydown',e=>{
 if(e.key==='Escape'){if(!menu.hidden)closeMenu();else if(!drawer.hidden)closeDrawer();else{setTool('pan');S.mark=null;S.links=[];repaint()}return}
 if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='k'){e.preventDefault();el('jarvisBtn').click();return}
 if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)||e.metaKey||e.ctrlKey||e.altKey||!S.m)return;
 switch(e.key.toLowerCase()){
  case '/':e.preventDefault();searchMenu();break;
  case 'g':if(can('expression')){e.preventDefault();geneMenu()}break;
  case 'v':setTool('pan');break;case 'l':setTool('lasso');break;case 'b':setTool('box');break;
  case '+':case '=':magnify(2);break;case '-':magnify(.5);break;case '0':home();break;
  case 'arrowup':case 'arrowdown':case 'arrowleft':case 'arrowright':{
   if(e.target!==controls)return;e.preventDefault();
   let x=+(e.key==='ArrowRight')-(e.key==='ArrowLeft'),y=+(e.key==='ArrowDown')-(e.key==='ArrowUp');
   travel(S.cam.x+x*90/S.cam.s,S.cam.y+y*90/S.cam.s,zoom(),180,false);
  }
 }
});

const stateOf=()=>({m:S.m,by:S.by,focus:S.focus,cam:{...S.cam},scale:zoom(),filters:S.filters,layer:S.layer,ab:S.ab,active:S.active,cell:S.cell,mark:S.mark,links:S.links,space:S.space,results:S.results});
const makeButton=(key,text,glyph='',cls='')=>`<button class="btn ${cls}" data-op="${key}">${glyph?icon(glyph):''}<span>${esc(text)}</span></button>`;

function goBack(){
 if(!S.history.length)return;const last=S.history.pop();closeDrawer();closeMenu();fly=null;throwV=null;wheel=null;
 const {scale,...saved}=last;Object.assign(S,saved);loadSeq++;dock.sync();S.cam.s=S.fit*scale;
 el('mapName').textContent=S.m.name;document.title=`${S.m.name} · Orrery`;
 el('backMap').hidden=!S.history.length;syncSelection();setTool('pan');applyView(globalView());setMapTiles();maskDirty=true;repaint();
}
el('backMap').onclick=goBack;

function switchSpace(target){
 if(!S.m.capabilities.spaces.includes(target)||target===S.space)return;launchSeq++;
 S.space=target;S.links=[];repaint();
 el('spaceSize').textContent=`${fmt(S.m.capabilities.dimensions[target])}D`;
 $$('[data-space]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.space===target));
 el('researchResult')?.replaceChildren();
 if(S.mode==='cell'&&S.cell)neighbors(S.cell);
}
function spaceToggle(){
 const {spaces,dimensions}=S.m.capabilities;
 if(!spaces?.length)return '';
 const size=sp=>`${fmt(dimensions[sp])}D`;
 const title=`<h3 class="spaceTitle">Analysis space <span id="spaceSize" aria-live="polite">${size(S.space)}</span></h3>`;
 if(spaces.length===1)return `${title}<div class="caption">${esc(spaceLabel(S.space))} · ${fmt(dimensions[S.space])} dimensions</div>`;
 return `${title}<div class="segments spaceChoices" role="group" aria-label="Analysis space">${spaces.map(k=>`<button data-space="${esc(k)}" aria-pressed="${k===S.space}" title="${size(k)}">${esc(spaceLabel(k))}</button>`).join('')}</div>
  <div class="caption spacehint">Changes comparisons, not map positions.</div>`;
}
function resultArea(){return '<div id="researchResult" aria-live="polite"></div>'}
function bindWorkbench(container,ref){
 const isGroup=!!ref.selection,selection=isGroup?S.ab[S.active]:null,p=S.cell;
 container.innerHTML=`${can('subcluster')||can('blast')?spaceToggle():''}
  ${!isGroup&&p?.quantity?row(p.quantity,p.category?pretty(p.category):p.value==null?'Not measured':sig(p.value)):''}
  <div class="toolGrid">
   ${can('blast')?makeButton('blast','Neighbor BLAST','search'):''}
   ${can('annotation')?makeButton('annotation','Annotate','spark'):''}
   ${isGroup&&selection.rows>=4&&can('subcluster')?makeButton('umap','Subcluster','cluster'):''}
   ${isGroup&&can('markers')&&selection.rows>1?makeButton('markers',S.ab.every(Boolean)?'A vs B genes':'Marker genes','dna'):''}
   ${isGroup&&can('programs')&&selection.rows>=6?makeButton('programs','Gene programs','link'):''}
   ${isGroup&&S.ab.every(Boolean)?makeButton('compare','Compare A / B','compare'):''}
   ${isGroup&&can('labels')&&selection.rows>1?makeButton('labels','Label every cell','cell'):''}
   ${!isGroup&&can('expression')?makeButton('genes','Find a gene','dna'):''}
   ${isGroup?`<a class="btn" href="/export/${encodeURIComponent(S.m.id)}/${encodeURIComponent(S.m.rev)}/${encodeURIComponent(ref.selection)}.csv" download>${icon('download')}Export CSV</a>`:''}
  </div>
  ${resultArea()}`;
 container.querySelectorAll('[data-space]').forEach(b=>b.onclick=()=>switchSpace(b.dataset.space));
 container.querySelectorAll('[data-op]').forEach(b=>b.onclick=()=>runOp(b.dataset.op,ref).catch(fail));
 if(!isGroup&&can('blast'))neighbors(p);
}

let nearbySeq=0;
async function neighbors(p){
 const sid=++nearbySeq,space=S.space,rev=S.m.rev;if(!can('blast'))return;
 try{
  const ans=await api('blast',{...scope(),row:p.row,space,k:15});
  if(sid!==nearbySeq||S.cell!==p||S.mark!==p||S.mode!=='cell'||S.m.rev!==rev||space!==S.space)return;
  if(el('researchResult')?.hasChildNodes())return;
  S.links=ans.target.atlas===S.m.id?ans.hits.map(h=>({...h,cross:h.same_group===false})):[];repaint();
  if(el('researchResult')&&!el('researchResult').hasChildNodes()){
   const sum=ans.summary;
   el('researchResult').innerHTML=`<h3>Nearest neighbors</h3><div class="caption">${fmt(ans.hits.length)} in ${esc(ans.space_name)} (${fmt(ans.dimensions)}D) · ${sig(sum.mean_similarity)} mean cosine</div>${research.distribution(sum.label_counts)}`;
  }
 }catch(e){if(S.cell===p&&S.mode==='cell'&&sid===nearbySeq)errorInPanel(e)}
}

function opBlock(title,content){
 const target=el('researchResult');if(!target)return;
 target.innerHTML=`<h3>${esc(title)}</h3>${content}`;target.scrollIntoView({block:'nearest'});
}
function errorInPanel(e){let r=el('researchResult');if(r){r.innerHTML=`<div class="inline-error">${esc(e.message)}</div>`;r.scrollIntoView({block:'nearest'})}else fail(e)}
async function watchJob(job,onProgress){
 let after=-1;
 for(;;){
  const s=await api('job',{job,after});after=s.serial;
  onProgress?.(s.message,s);
  if(s.state==='done')return s.result;
  if(s.state==='failed')throw new Error(s.error||'Analysis could not finish.');
 }
}
function showRun(label,text){
 const box=el('researchResult');if(!box)return;
 if(!el('jobProgress'))opBlock(label,'<div class="doing"><i class="spinner"></i><span id="jobProgress"></span></div>');
 if(el('jobProgress'))el('jobProgress').textContent=text;
}
function jobSummary(kind,ans){
 if(kind==='subcluster')return `${plural(ans.rows)} mapped into ${plural(ans.clusters,'cluster')}.`;
 if(kind==='programs')return `${ans.n_programs} programs from ${fmt(ans.covered_rows)} cells: ${ans.programs.slice(0,3).map(p=>p.label).join('; ')}.`;
 if(kind==='markers')return `${fmt(ans.n_genes_tested)} genes tested. Top: ${ans.markers.slice(0,5).map(m=>m.gene).join(', ')||'none'}.`;
 if(kind==='annotation')return `Predicted: ${pretty(ans.prediction.primary_label)} (${pct(ans.prediction.vote_share,1)} neighbor vote).`;
 if(kind==='blast')return `${ans.hits.length} neighbors · ${sig(ans.summary.mean_similarity)} mean cosine.`;
 if(kind==='compare')return `A (${fmt(ans.counts[0])}) vs B (${fmt(ans.counts[1])}) · JS ${sig(ans.js_divergence_bits)} bits.`;
 if(kind==='labels')return `${fmt(ans.assigned)} cells labeled.`;
 if(kind==='expression')return ans.expressing!=null?`${ans.name}: ${fmt(ans.expressing)} expressing cells.`:`${ans.name} mapped (scaled values).`;
 return 'Ready.';
}
function refNow(){
 if(S.focus==='cell'&&S.cell)return {row:S.cell.row};
 if(S.ab[S.active])return {selection:S.ab[S.active].selection};
 throw new Error('Click a cell or draw a selection first.');
}
const actionNames={subcluster:'Selection UMAP',markers:'Marker genes',programs:'Gene programs',blast:'Neighbor BLAST',annotation:'kNN Annotation',expression:'Gene expression',compare:'Compare selections',labels:'Cellwise transfer'};
let launchSeq=0;

async function runOp(name,ref={},extra={},viaJarvis=false){
 if(name==='genes')return geneMenu();
 if(name==='umap')return umapOptions(ref);
 if(name==='programs'&&!extra.n)return programOptions(ref);
 let options={...scope(),...ref,...extra,space:S.space};
 if(name==='expression')delete options.space;
 if((name==='markers'&&S.ab.every(Boolean))||name==='compare'){
  if(!S.ab.every(Boolean))throw new Error('Save both A and B to compare them.');
  options.selection=S.ab[0].selection;options.other=S.ab[1].selection;
 }
 const n=++launchSeq,rev=S.m.rev,results=S.results,r=el('researchResult'),label=actionNames[name]||pretty(name);
 const current=()=>n===launchSeq&&results===S.results;
 const status=msg=>{if(!current())return;if(viaJarvis){if(el('replyWait'))el('replyWait').textContent=msg}else if(r&&r===el('researchResult'))showRun(label,msg)};
 if(r&&!viaJarvis)r.replaceChildren();status('Preparing selected data');
 try{
  const first=await api(name,options),ans=first.job?await watchJob(first.job,status):first;
  if(!current())return {cancelled:true};
  const entry={kind:name,summary:jobSummary(name,ans),result:ans,options,rev};
  S.results[name]=entry;S.latest=entry;
  if(name==='subcluster'){
   const before=stateOf();S.history.push(before);
   await loadMap(ans.atlas,{keep:viaJarvis,portal:true});
   if(S.m.id!==ans.atlas){S.history.pop();throw new Error('Could not open Selection UMAP.')}
   S.latest=entry;S.results.subcluster=entry;
   if(!viaJarvis)notice(entry.summary);
  }else if(name==='labels'){
   S.by=S.m.default;S.layer=ans;legend();setMapTiles();if(!viaJarvis&&r&&r===el('researchResult'))renderResult(entry);
  }else if(name==='expression'){
   S.by=S.m.default;S.layer=ans;legend();setMapTiles();
   if(!viaJarvis){if(r&&r===el('researchResult'))opBlock(label,`<p>${esc(entry.summary)}</p>`);else notice(entry.summary)}
  }else{
   if(viaJarvis){if(name==='blast'||name==='annotation')research.link(ans,ans.hits||[],{fit:true})}
   else if(r===el('researchResult')&&r)renderResult(entry);else notice(entry.summary);
  }
  return entry;
 }catch(e){if(!current())return {cancelled:true};if(viaJarvis)throw e;if(r&&r===el('researchResult'))errorInPanel(e);else fail(e)}
}

function umapOptions(ref){
 const s=S.ab.find(a=>a?.selection===ref.selection);if(!s||s.rows<4)return notice('Select at least 4 cells to fit UMAP.');
 opBlock('Fresh UMAP',`<form id="umapForm"><p class="caption">All ${fmt(s.rows)} selected cells · ${esc(spaceLabel(S.space))} · ${fmt(S.m.capabilities.dimensions[S.space])}D</p>
  <label>Clustering<select name="method"><option value="leiden">Leiden</option><option value="kmeans">k-means</option></select></label>
  <div class="formColumns"><label id="resBox">Resolution<input name="resolution" type="number" step="any" min="0.01" value="1" required></label>
  <label id="kBox" hidden>Clusters<input name="k" type="number" min="2" max="${s.rows-1}" value="${Math.min(s.rows-1,6)}" required></label>
  <label>Neighbors<input name="neighbors" type="number" min="2" max="${s.rows-1}" value="${Math.min(s.rows-1,15)}" required></label></div>
  <label>Minimum distance<input name="min_dist" type="number" step="any" min="0" max="1" value="0.1" required></label>
  <button class="btn primary full" id="fitUmap">${icon('cluster')}Fit UMAP</button></form>`);
 const form=el('umapForm');form.elements.method.onchange=e=>{el('resBox').hidden=e.target.value==='kmeans';el('kBox').hidden=!el('resBox').hidden};
 form.onsubmit=e=>{e.preventDefault();const f=new FormData(form);runOp('subcluster',ref,{method:f.get('method'),k:+f.get('k'),neighbors:+f.get('neighbors'),min_dist:+f.get('min_dist'),resolution:+f.get('resolution')}).catch(fail)};
 form.scrollIntoView({block:'nearest'});
}
function programOptions(ref){
 opBlock('Gene programs',`<form id="programForm"><p class="caption">Extract non-negative gene expression programs (NMF) from the selected cells.</p><label>Programs<input type="number" name="n" min="1" max="15" value="5" required></label><button class="btn primary full" id="fitPrograms">${icon('dna')}Extract programs</button></form>`);
 el('programForm').onsubmit=e=>{e.preventDefault();runOp('programs',ref,{n:+new FormData(e.target).get('n')}).catch(fail)};
}

async function flyHit(hit,target){
 const results=S.results;let rev=target.rev;
 const p=await api('inspect',{atlas:target.atlas,rev,row:hit.row});
 if(results!==S.results)return;
 while(target.atlas===S.m.id&&rev!==S.m.rev){
  const m=S.m,data=await positions(m,[p]);if(results!==S.results)return;
  [p.x,p.y]=data.positions[p.row];rev=m.rev;
 }
 if(target.atlas!==S.m.id){await loadMap(target.atlas,{keep:true,rev:target.rev})}
 if(Object.keys(S.filters).length)setFilters({});
 S.mark=p;S.links=[];S.cell=p;S.focus='cell';travel(p.x,p.y,Math.max(Math.min(zoom(),300),25),820);
 if(!drawer.hidden){foot.innerHTML=`<button class="btn full" id="inspectHit">${icon('cell')}Inspect ${esc(cellLabel(p))}</button>`;el('inspectHit').onclick=()=>openCell(p)}
}

function renderResult(entry){
 if(entry.rev!==S.m.rev)return;S.displayed=entry;
 const {kind:name,result:a}=entry;let content='';
 if(['blast','annotation','labels'].includes(name)){research.display(entry);return}
 if(name==='markers'){
  const show=(list,label)=>`<div class="between miniIntro"><span>${label}</span><span>${a.is_scaled?'Δ mean':'Δ log₂'} · FDR</span></div>`+list.slice(0,15).map(g=>{const eff=a.is_scaled||g.log2fc==null?(g.mean_diff??(g.mean_a-g.mean_b)):g.log2fc;return `<button class="item marker" data-symbol="${esc(g.var_name||g.gene)}"><span class="copy"><strong>${esc(g.gene)}</strong><small>${a.is_scaled||g.pct_a==null?`mean ${Number(g.mean_a).toFixed(2)} vs ${Number(g.mean_b).toFixed(2)}`:`${pct(g.pct_a,1)} vs ${pct(g.pct_b,1)} expressing`}</small></span><span class="end">${eff>0?'+':''}${Number(eff).toFixed(2)}<small>${Number(g.fdr).toExponential(1)}</small></span></button>`}).join('');
  content=`<div class="caption">${esc(a.mode)} · ${fmt(a.n_genes_tested)} genes tested. Click any gene to color the map.</div>
   ${row('Selected cells',fmt(a.selected_rows))}${row('Comparison cells',fmt(a.other_rows))}
   ${show(a.markers,'Higher in selection')}${show(a.downregulated,'Lower in selection')}
   <details><summary>Method</summary><p class="caption">Cell-level Welch t-test with Benjamini–Hochberg FDR. ${esc(a.normalization)}</p></details>`;
 }else if(name==='programs'){
  content=`<div class="caption">${a.n_programs} programs · ${fmt(a.covered_rows)} cells · ${fmt(a.n_genes_used)} genes.</div>
   ${a.programs.map((p,i)=>`<section class="program"><div class="between"><span class="overline">Program ${i+1}</span><span class="caption">${pct(p.active_fraction,1)} active</span></div><h3>${esc(p.label)}</h3><p class="caption">${esc(p.gene_list.join(' · '))}</p><button class="btn full" data-program="${i}">${icon('palette')}Map activity</button></section>`).join('')}
   <details><summary>Method</summary><p class="caption">${esc(a.method)} · ${fmt(a.iterations)} iterations · R² ${sig(a.reconstruction_r2)}.</p></details>`;
 }else if(name==='compare'){
  const [n,m]=a.counts,f=S.m.fields[a.by];
  content=`<div class="caption">${esc(f.name)} · ${fmt(a.overlap)} shared cells. Ranked by share difference.</div>
   ${a.groups.slice(0,30).map(g=>`<div class="diffRow"><div class="between"><span>${esc(pretty(f.names[g.id]))}</span><span class="caption">${g.diff>0?'+':''}${(100*g.diff).toFixed(1)} pp</span></div>${[['A',g.a,n],['B',g.b,m]].map(([label,v,t])=>`<div class="track"><span>${label}</span><i><i style="width:${100*v/t}%"></i></i><small>${pct(v,t)}</small></div>`).join('')}</div>`).join('')}
   ${row('Jensen–Shannon divergence',sig(a.js_divergence_bits)+' bits')}`;
 }else if(name==='expression')content=`<p>${esc(entry.summary)}</p>`;
 opBlock(actionNames[name],content);
 const target=el('researchResult');if(!target)return;
 target.querySelectorAll('[data-symbol]').forEach(b=>b.onclick=()=>plotGene([b.dataset.symbol]));
 target.querySelectorAll('[data-program]').forEach(b=>b.onclick=()=>{const p=a.programs[+b.dataset.program];plotGene(p.gene_list,p.gene_weights)});
 body.scrollTop=target.offsetTop-body.offsetTop-14;
}
function plotGene(names,weights){return runOp('expression',{},{genes:names,weights}).catch(fail)}

let geneSeq=0,geneTimer;
async function geneMenu(){
 if(!can('expression'))return notice('No gene expression matrix indexed in this bundle.');
 const resultsFor=S.results;
 panel('genes','Gene expression','dna',`<input id="geneQuery" type="search" placeholder="Search gene symbol or ID…" autocomplete="off" aria-label="Find a gene"><div id="geneCoverage" class="caption" style="margin:10px 0"></div><div id="geneBasket" class="tagRow"></div><div id="geneList"></div>${resultArea()}`,
 '<div class="caption">Click a gene to color the map, or add multiple genes to map their mean activity.</div>');
 const input=el('geneQuery');let basket=new Set();
 const current=()=>S.results===resultsFor&&S.mode==='genes'&&el('geneQuery')===input;
 function updateBasket(){
  const b=el('geneBasket');if(!b)return;
  b.innerHTML=[...basket].map(g=>`<button class="tag" data-del="${esc(g)}">${esc(g)}${icon('close')}</button>`).join('')+(basket.size?'<button class="btn full" id="mapSet">Map gene set</button>':'');
  b.querySelectorAll('[data-del]').forEach(d=>d.onclick=()=>{basket.delete(d.dataset.del);updateBasket()});
  if(el('mapSet'))el('mapSet').onclick=()=>plotGene([...basket]);
 }
 async function results(){
  const sid=++geneSeq;if(!current())return;const text=input.value.trim();
  const list=el('geneList');list.innerHTML='<div class="doing"><i class="spinner"></i>Searching genes</div>';
  try{
   const ans=await api('genes',{...scope(),q:text});if(sid!==geneSeq||!current())return;
   el('geneCoverage').textContent=`${fmt(ans.n_genes)} genes indexed from ${ans.source_slot||'X'} across ${fmt(ans.covered_rows)} cells · ${ans.normalization}`;
   const scaled=!!ans.is_scaled;
   list.innerHTML=`<div class="between miniIntro"><span>${text?'Matching genes':scaled?'Indexed genes':'Most widely expressed'}</span><span>${scaled?'Mean':'Expressing'}</span></div>`+ans.results.map((g,i)=>`<div class="geneRow"><button class="item gene" data-gene="${i}"><span class="copy"><strong>${esc(g.display_name||g.gene)}</strong>${g.display_name&&g.display_name!==g.gene?`<small>${esc(g.gene)}</small>`:(scaled||g.expressing_cells==null?'':`<small>${fmt(g.expressing_cells)} cells</small>`)}</span><span class="end">${scaled||g.pct_expressing==null?Number(g.mean_expr).toFixed(2):`${Number(g.pct_expressing).toFixed(1)}%`}</span></button><button class="iconbtn" data-add="${i}" title="Add to gene set" aria-label="Add ${esc(g.display_name||g.gene)}">${icon('plus')}</button></div>`).join('');
   if(!ans.results.length)list.innerHTML='<div class="empty">No matching gene symbol or ID.</div>';
   list.querySelectorAll('[data-gene]').forEach(b=>b.onclick=()=>{const g=ans.results[+b.dataset.gene];plotGene([g.gene])});
   list.querySelectorAll('[data-add]').forEach(b=>b.onclick=()=>{const g=ans.results[+b.dataset.add];basket.add(g.display_name||g.gene);updateBasket()});
  }catch(e){if(sid===geneSeq&&current())errorInPanel(e)}
 }
 input.oninput=()=>{clearTimeout(geneTimer);geneSeq++;geneTimer=setTimeout(results,140)};
 input.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();el('geneList')?.querySelector('[data-gene]')?.click()}};
 input.focus();results();
}

function showResult(entry){
 panel('result',actionNames[entry.kind]||'Result','spark',resultArea(),'<button class="btn full" id="toChat">'+icon('spark')+'Back to Jarvis</button>');
 el('toChat').onclick=()=>assistant.open();
 if(entry.kind==='subcluster')opBlock('Fresh UMAP',`<p>${esc(entry.summary)}</p>`);else renderResult(entry);
}

const bridge={S,el,esc,fmt,pretty,icon,row,swatch,pct,sig,short,body,foot,scope,api,zoom,screen,bounds,repaint,fail,notice,
 panel,closeDrawer,home,travel,selectRegion,colorBy,numericColor,setFilters,flyGroup,searchHits,loadMap,runOp,watchJob,refNow,actionNames,
 can,flyHit,cellLabel,showResult};
research=bridge.research=createResearch(bridge);
assistant=createJarvis(bridge);
const dock=layoutControls({...bridge,pop,closeMenu,select:switchLayout,spaceLabel,analysisSpace});

window.mapHealth=()=>({renderer:renderer?.device,visibleTiles:renderer?.visibleTiles,visibleBytes:renderer?.visibleBytes,webglSubmitMs:renderer?.drawMs,tiles:renderer?.tiles.size,cacheBytes:renderer?.bytes,transferred:renderer?.fetched,vertices:renderer?.used,lod:renderer?.lod,target:renderer?.target,pending:renderer?.pending,zoom:zoom(),view:S.view?.cells,bounds:bounds()});

async function init(){
 try{
  const data=await api('catalog');
  S.maps=data.maps;S.layouts=data.layouts||{};S.tours=data.tours||{};S.defaults=data.defaults||{};S.copilot=data.copilot||{configured:false};
  if(!S.maps.length)throw new Error('No atlas loaded.');
  const params=new URLSearchParams(location.search);
  const desired=params.get('atlas'),key=S.maps.find(m=>m.id===desired)?.id||S.maps[0].id;
  const reqLayout=params.get('layout')||S.defaults.layout;
  const options=S.layouts[key]||[],layout=(options.find(o=>o.id===reqLayout)||options.find(o=>o.source_key===reqLayout))?.id;
  await loadMap(key,{layout,by:params.get('by')||S.defaults.color_by,space:params.get('space')||S.defaults.space});
 }catch(e){fail(e)}
}
init();
