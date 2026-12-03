// Browser rendering only: every selected coordinate is a stored VAFT state.
const NS = 'http://www.w3.org/2000/svg';
const colours = {lcfs:'#172337',surface:'#a6a6a6',rational:'#1c67d2',island:'#1c67d2',separatrix:'#174f9f',passing:'#93bce8',o_point:'#1c67d2',x_point:'#163774',width:'#172337',field_line:'#a6a6a6',b_direction:'#174f9f',grad_b_direction:'#7c3aed',curvature_direction:'#7c3aed',drift_direction:'#c2410c',gc_radius:'#64748b'};
// Frame-label and headline-equation sizes as fractions of the scene's larger drawn side.
const FRAME_FONT = .04, EQUATION_FONT = .04;
const particleColour = style => /\belectron\b/i.test(style) ? '#1c67d2' : /\bion\b/i.test(style) ? '#d63027' : null;
// Significant figures with true scientific notation (m × 10ⁿ, Unicode minus)
// outside [1e-2, 1e4); readouts use 4 figures, axis ticks 3.
const SUPERSCRIPT = {'-':'⁻','0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹'};
export function formatNumber(v, digits = 4) {
  if (v === 0) return '0';
  const sign = v < 0 ? '−' : '', a = Math.abs(v), plain = a.toPrecision(digits);
  if (a >= 1e-2 && a < 1e4 && !plain.includes('e')) return sign + plain;
  const [m, e] = a.toExponential(digits - 1).split('e');
  return `${sign}${m} × 10${String(Number(e)).replace(/./g, c => SUPERSCRIPT[c])}`;
}
const cache = new Map();
const svg = (name) => document.createElementNS(NS, name);
function check(data) {
  if (data.schema_version !== 1 || data.interpolation !== 'none' || !Array.isArray(data.states) || data.states.length < 2 || data.driver?.values?.length !== data.states.length || !data.driver.unit || !(data.fps > 0)) throw Error('Unsupported scientific-state artifact');
  if (!['phase','physical_time','parameter','process_stage','iteration'].includes(data.driver.kind)) throw Error('Unsupported scientific driver');
  if(data.coordinates?.system!=='scene_cartesian'||data.coordinates?.unit!=='cm'||data.coordinates?.dtype!=='float64'||data.driver.values.some(v=>typeof v!=='number'))throw Error('Unsupported scientific coordinates');
  const finite = (v) => { if (typeof v === 'number' && !Number.isFinite(v)) throw Error('Non-finite state'); if (v && typeof v === 'object') Object.values(v).forEach(finite); };
  finite(data);
  if (data.bounds.length !== 4 || data.bounds[2] <= data.bounds[0] || data.bounds[3] <= data.bounds[1]) throw Error('Invalid bounds');
  if (new Set(data.order).size !== data.order.length || !data.order.length) throw Error('Duplicate semantic IDs');
  for (const state of data.states) {
    const rows = [...data.static,...state];
    if (rows.length !== data.order.length || new Set(rows.map(r=>r.id)).size !== rows.length || rows.some(r=>!data.order.includes(r.id))) throw Error('State element mismatch');
    for (const r of rows) {
      const point = p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite);
      if (r.type === 'polyline' ? !Array.isArray(r.points) || !r.points.length || !r.points.every(point) : r.type === 'arrow' ? !point(r.start) || !point(r.end) : ['marker','label'].includes(r.type) ? !point(r.at) : true) throw Error('Unsupported geometry');
    }
  }
  if ((data.observables || []).some(o=>o.values.length !== data.states.length || !o.unit)) throw Error('Observable state mismatch');
  if (data.panel !== undefined && (typeof data.panel !== 'object' || ![...(data.panel.conventions||[]),...(data.panel.parameters||[])].every(c=>typeof c === 'string') || (data.panel.headline !== undefined && (typeof data.panel.headline !== 'string' || !data.panel.headline)) || ['conventions','parameters','equations'].some(k=>data.panel[k] !== undefined && !Array.isArray(data.panel[k])) || ![...(data.panel.equations||[])].every(e=>typeof e?.label === 'string' && typeof e?.tex === 'string'))) throw Error('Invalid side panel');
}
async function artifact(url, hash, signal) {
  const key = `${url}:${hash}`;
  if (cache.has(key)) return cache.get(key);
  const response = await fetch(url, {signal});
  if (!response.ok) throw Error(`Scientific data unavailable (${response.status})`);
  const bytes = await response.arrayBuffer();
  if (hash) {
    const sum = [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
    if (sum !== hash) throw Error('Scientific data integrity mismatch');
  }
  const data = JSON.parse(new TextDecoder().decode(bytes)); check(data);
  if (cache.size >= 2) cache.delete(cache.keys().next().value);
  cache.set(key,data); return data;
}
export async function mount(root, {signal, onPlay}) {
  const data = await artifact(root.dataset.artifact, root.dataset.sha256, signal);
  if (signal.aborted || !root.isConnected) throw new DOMException('Cancelled','AbortError');
  const panel = document.createElement('div'); panel.className = 'va-player';
  const stage = svg('svg'); stage.classList.add('va-stage'); stage.setAttribute('role','img'); stage.setAttribute('aria-label',`${data.builder}: stored scientific state`);
  const [x0,y0,x1,y1] = data.bounds;
  stage.setAttribute('viewBox',`${x0} ${-y1} ${x1-x0} ${y1-y0}`);
  const group = svg('g'); group.setAttribute('transform','scale(1,-1)'); stage.append(group);
  const defs = svg('defs'), tip = svg('marker'), triangle = svg('path');
  // Unique marker IDs prevent cross-player DOM collisions.
  tip.id = `va-tip-${crypto.randomUUID()}`; tip.setAttribute('viewBox','0 0 10 10'); tip.setAttribute('refX','9'); tip.setAttribute('refY','5'); tip.setAttribute('markerWidth','6'); tip.setAttribute('markerHeight','6'); tip.setAttribute('orient','auto-start-reverse');
  triangle.setAttribute('d','M 0 0 L 10 5 L 0 10 z'); triangle.setAttribute('fill','context-stroke'); tip.append(triangle);defs.append(tip);stage.prepend(defs);
  const nodes = new Map();
  const rows = new Map([...data.static,...data.states[0]].map(r=>[r.id,r]));
  function paint(row) {
    const charge = row.type === 'marker' && (row.role === 'ion_particle' ? '+' : row.role === 'electron_particle' ? '−' : null);
    let el = nodes.get(row.id);
    if (!el) {
      el = svg(charge ? 'g' : row.type === 'marker' ? (row.kind === 'x' ? 'path' : 'circle') : row.type === 'label' ? 'text' : 'path');
      el.dataset.element = row.id; el.dataset.role = row.role; nodes.set(row.id,el); group.append(el);
      el.setAttribute('stroke',particleColour(row.style) || colours[row.role] || (row.style === 'axis' ? '#64748b' : '#334155'));
      el.setAttribute('stroke-width',row.role === 'separatrix' ? '.027' : '.015');
      el.setAttribute('fill',row.type === 'marker' && row.kind !== 'x' ? el.getAttribute('stroke') : 'none');
      if (row.role === 'rational' || row.role === 'gc_trail') el.setAttribute('stroke-dasharray','.09 .06');
      if (row.style === 'guide') {el.setAttribute('stroke','#94a3b8');el.setAttribute('stroke-dasharray','.04 .08');if(row.type==='marker')el.setAttribute('fill','#94a3b8');}
      if (charge) {
        const ball=svg('circle');ball.setAttribute('r','.11');ball.setAttribute('fill',el.getAttribute('stroke'));
        const sign=svg('text');sign.textContent=charge;sign.setAttribute('transform','scale(1,-1)');sign.setAttribute('text-anchor','middle');sign.setAttribute('dominant-baseline','central');sign.setAttribute('font-family','sans-serif');sign.setAttribute('font-size','.17');sign.setAttribute('font-weight','700');sign.setAttribute('fill','white');sign.setAttribute('stroke','none');
        el.setAttribute('aria-label',charge==='+'?'Ion, positive charge':'Electron, negative charge');el.append(ball,sign);
      }
    }
    if (row.type === 'polyline') el.setAttribute('d',row.points.map((p,i)=>`${i?'L':'M'}${p[0]},${p[1]}`).join(' ') + (row.closed?' Z':''));
    else if (row.type === 'arrow') {
      el.setAttribute('d',`M${row.start} L${row.end}`); el.setAttribute('marker-end',`url(#${tip.id})`);
      if (row.both) el.setAttribute('marker-start',`url(#${tip.id})`);
    } else if (row.type === 'marker') {
      const [x,y] = row.at;
      if (charge) el.setAttribute('transform',`translate(${x},${y})`);
      else if (row.kind === 'x') el.setAttribute('d',`M${x-.07},${y-.07} L${x+.07},${y+.07} M${x-.07},${y+.07} L${x+.07},${y-.07}`);
      else {el.setAttribute('cx',x);el.setAttribute('cy',y);el.setAttribute('r',row.kind==='.'?'.02':'.06');}
    } else {
      const axis = /^axis\b/.test(row.style || '');
      el.setAttribute('transform',`translate(${row.at[0]},${row.at[1]}) scale(1,-1)`); const big = axis || /^(frame|direction)\b/.test(row.style||'');
      // Frame labels are a fixed fraction of the scene's larger side in every replay (FRAME_FONT; _replay.LABEL_CHAR_FRACTION).
      el.setAttribute('font-size',big ? String(FRAME_FONT*Math.max(x1-x0,y1-y0)-FRAME_FONT*.8) : '.18');
      el.setAttribute('fill',colours[row.role] || (axis ? '#64748b' : '#172337')); if(axis) el.setAttribute('font-style','italic');
      if (row.anchor === 'west') el.setAttribute('text-anchor','start'); else if (row.anchor === 'east') el.setAttribute('text-anchor','end'); else el.setAttribute('text-anchor','middle');
      el.setAttribute('dominant-baseline','central');
      // A white halo keeps labels legible where they cross the orbit.
      el.setAttribute('stroke','white'); el.setAttribute('stroke-width','.05'); el.setAttribute('stroke-linejoin','round'); el.setAttribute('paint-order','stroke');
      el.textContent = row.text.replace(/\$/g,'');
    }
  }
  data.order.forEach(id=>paint(rows.get(id)));
  const controls = document.createElement('div'); controls.className = 'va-controls';
  const button = (label, fn) => {const b=document.createElement('button');b.type='button';b.textContent=label;b.addEventListener('click',fn,{signal});controls.append(b);return b;};
  let current=0, timer=null, speed=1, observer;
  const play = button('Play',()=>timer?pause():start());
  button('Previous',()=>{pause();select(Math.max(0,current-1));});
  button('Next',()=>{pause();select(Math.min(data.states.length-1,current+1));});
  button('Reset',()=>{pause();select(0);});
  const label=document.createElement('label');label.textContent='State ';const slider=document.createElement('input');slider.type='range';slider.min=0;slider.max=data.states.length-1;slider.step=1;slider.value=0;slider.setAttribute('aria-label',`${data.driver.name} stored state`);label.append(slider);controls.append(label);
  slider.addEventListener('input',()=>{pause();select(Number(slider.value));},{signal});
  const speedLabel=document.createElement('label');speedLabel.textContent='Presentation speed ';const speeds=document.createElement('select');speeds.setAttribute('aria-label','Presentation speed');
  for(const value of [.25,.5,1,2,4]){const option=document.createElement('option');option.value=value;option.textContent=`${value}×`;option.selected=value===1;speeds.append(option);}
  speeds.addEventListener('change',()=>{speed=Number(speeds.value);if(timer){pause();start();}},{signal});speedLabel.append(speeds);controls.append(speedLabel);
  const dialog=document.createElement('dialog');dialog.className='va-dialog';dialog.setAttribute('aria-label',`${data.builder} enlarged scientific replay`);
  const enlarge=button('Enlarge',()=>{
    if(dialog.open){dialog.close();return;}
    root.append(dialog);dialog.append(panel);panel.classList.add('va-enlarged');enlarge.setAttribute('aria-pressed','true');dialog.showModal();enlarge.focus();
  });enlarge.setAttribute('aria-pressed','false');
  dialog.addEventListener('close',()=>{if(!signal.aborted){panel.classList.remove('va-enlarged');root.append(panel);dialog.remove();enlarge.setAttribute('aria-pressed','false');enlarge.focus();}},{signal});
  const readout=document.createElement('output');readout.className='va-readout';
  // The representative equation sits inside the figure; diagnostics, equations,
  // conventions and parameters are collapsed toggles below the controls. TeX is typeset by
  // the page's MathJax.
  const figure=document.createElement('div');figure.className='va-figure';figure.append(stage);
  const toggles=document.createElement('div');toggles.className='va-toggles';
  if(data.panel){
    if(data.panel.headline){const eq=document.createElement('div');eq.className='va-figure-equation';eq.textContent=`\\(\\displaystyle ${data.panel.headline}\\)`;figure.append(eq);typeset(eq);}
    const toggle=(name,fill)=>{const box=document.createElement('details');box.className='va-toggle';const summary=document.createElement('summary');summary.textContent=name;box.append(summary);fill(box);toggles.append(box);typeset(box);};
    const list=items=>box=>{const ul=document.createElement('ul');for(const c of items){const li=document.createElement('li');li.textContent=c;ul.append(li);}box.append(ul);};
    if(data.panel.equations?.length)toggle('Equations',box=>{for(const e of data.panel.equations){const row=document.createElement('div');row.className='va-equation';const name=document.createElement('span');name.textContent=e.label;const math=document.createElement('div');math.textContent=`\\[${e.tex}\\]`;row.append(name,math);box.append(row);}});
    if(data.panel.conventions?.length)toggle('Conventions',list(data.panel.conventions));
    if(data.panel.parameters?.length)toggle('Parameters',list(data.panel.parameters));
  }
  panel.append(figure,readout,controls,toggles);
  function typeset(el,done=()=>{}){const run=()=>{if(!window.MathJax?.typesetPromise)return false;window.MathJax.typesetPromise([el]).then(done,()=>{});return true;};if(!run())window.addEventListener('load',run,{once:true,signal});}
  const traces=[];
  // Diagnostics: the observable traces, a named toggle placed before the panel toggles.
  const diagnostics=document.createElement('details');diagnostics.className='va-toggle va-diagnostics';
  const diagnosticsSummary=document.createElement('summary');diagnosticsSummary.textContent='Diagnostics';diagnostics.append(diagnosticsSummary);
  if((data.observables||[]).length)toggles.prepend(diagnostics);
  const unitText=u=>u==='1'?'':` ${u}`;
  for(const observable of data.observables || []){
    const title=document.createElement('p');title.className='va-trace-label';
    const name=document.createElement('span');name.textContent=observable.name;title.append(name);
    if(observable.symbol){
      // TeX typeset once by the page's MathJax; without it only the name shows.
      const symbol=document.createElement('span');symbol.className='va-trace-symbol';symbol.hidden=true;symbol.textContent=`\\(${observable.symbol}\\)`;title.append(' ',symbol);
      typeset(symbol,()=>{symbol.hidden=false;});
    }
    const value=document.createElement('span');value.className='va-trace-value';title.append(' = ',value);
    const plot=svg('svg');plot.classList.add('va-trace');plot.setAttribute('role','img');plot.setAttribute('aria-label',`${observable.name} (${observable.unit}) versus ${data.driver.name}`);
    diagnostics.append(title,plot);traces.push({observable,value,plot});
  }
  // Pixel-unit axes, redrawn on resize so tick text keeps its size at any width.
  function drawTrace(t){
    const n=data.states.length,vals=t.observable.values,W=Math.max(260,Math.round(t.plot.clientWidth||600)),H=140,L=92,R=14,T=10,B=40,w=W-L-R,h=H-T-B;
    const low=Math.min(...vals),high=Math.max(...vals),scale=Math.max(Math.abs(low),Math.abs(high)),span=high-low>1e-9*scale?high-low:0;
    const x=i=>L+w*i/(n-1),y=v=>span?T+h-h*(v-low)/span:T+h/2;
    t.plot.setAttribute('viewBox',`0 0 ${W} ${H}`);t.plot.setAttribute('height',H);t.plot.replaceChildren();
    const text=(at,s,anchor,extra)=>{const e=svg('text');e.setAttribute('x',at[0]);e.setAttribute('y',at[1]);e.setAttribute('text-anchor',anchor);e.setAttribute('font-size','11');e.setAttribute('font-family','system-ui,sans-serif');e.setAttribute('fill','#475569');if(extra)e.setAttribute('transform',extra);e.textContent=s;t.plot.append(e);};
    const axes=svg('path');axes.setAttribute('d',`M${L},${T} V${T+h} H${L+w}`);axes.setAttribute('stroke','#94a3b8');axes.setAttribute('fill','none');t.plot.append(axes);
    if(low<0&&high>0){const zero=svg('path');zero.setAttribute('d',`M${L},${y(0)} H${L+w}`);zero.setAttribute('stroke','#cbd5e1');zero.setAttribute('stroke-dasharray','3 3');t.plot.append(zero);text([L-7,y(0)+4],'0','end');}
    for(const v of span?[low,high]:[low]){const tick=svg('path');tick.setAttribute('d',`M${L-4},${y(v)} H${L}`);tick.setAttribute('stroke','#94a3b8');t.plot.append(tick);text([L-7,y(v)+4],formatNumber(v,3),'end');}
    for(const i of [0,Math.floor((n-1)/2),n-1]){const tick=svg('path');tick.setAttribute('d',`M${x(i)},${T+h} V${T+h+4}`);tick.setAttribute('stroke','#94a3b8');t.plot.append(tick);text([x(i),T+h+16],formatNumber(data.driver.values[i],3),'middle');}
    text([L+w/2,H-4],`${data.driver.name} [${data.driver.unit}]`,'middle');
    if(t.observable.unit!=='1')text([12,T+h/2],`[${t.observable.unit}]`,'middle',`rotate(-90 12 ${T+h/2})`);
    const line=svg('polyline');line.setAttribute('points',vals.map((v,i)=>`${x(i)},${y(v)}`).join(' '));line.setAttribute('fill','none');line.setAttribute('stroke',particleColour(t.observable.name)||'#1c67d2');line.setAttribute('stroke-width','1.5');
    t.cursor=svg('line');t.cursor.setAttribute('y1',T);t.cursor.setAttribute('y2',T+h);t.cursor.setAttribute('stroke','#64748b');t.x=x;t.plot.append(line,t.cursor);
  }
  const placeCursor=t=>{const at=t.x(current);t.cursor.setAttribute('x1',at);t.cursor.setAttribute('x2',at);};
  // The headline equation keeps one fraction of the scene's larger drawn side, whatever the letterboxing.
  const headline=figure.querySelector('.va-figure-equation');
  const fitHeadline=()=>{if(!headline)return;const r=stage.getBoundingClientRect();if(!r.width)return;const aspect=(x1-x0)/(y1-y0),w=Math.min(r.width,r.height*aspect),drawn=Math.max(w,w/aspect);headline.style.fontSize=`${EQUATION_FONT*drawn}px`;};
  const resize=new ResizeObserver(()=>{fitHeadline();traces.forEach(t=>{drawTrace(t);placeCursor(t);});});
  traces.forEach(t=>{drawTrace(t);resize.observe(t.plot);});resize.observe(stage);fitHeadline();
  signal.addEventListener('abort',()=>resize.disconnect(),{once:true});
  function select(index){current=index;slider.value=index;data.states[index].forEach(paint);root.dataset.state=index;readout.textContent=`${data.driver.name} = ${formatNumber(data.driver.values[index])} ${data.driver.unit} · state ${index+1}/${data.states.length} · ${data.fps} presentation fps`;
    for(const t of traces){placeCursor(t);t.value.textContent=`${formatNumber(t.observable.values[index])}${unitText(t.observable.unit)}`;}
  }
  function pause(){clearInterval(timer);timer=null;play.textContent='Play';root.dataset.playing='false';}
  function start(){onPlay();if(current===data.states.length-1)select(0);timer=setInterval(()=>{if(current===data.states.length-1)pause();else select(current+1);},1000/(data.fps*speed));play.textContent='Pause';root.dataset.playing='true';}
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();},{signal});
  document.addEventListener('keydown',e=>{if(e.key==='Escape'&&dialog.open){dialog.close();}},{signal});
  observer=new IntersectionObserver(entries=>{if(!entries[0].isIntersecting&&!dialog.open)pause();});observer.observe(root);
  signal.addEventListener('abort',()=>{pause();observer.disconnect();dialog.close();dialog.remove();panel.remove();},{once:true});
  root.append(panel);select(0);return {pause,select};
}
