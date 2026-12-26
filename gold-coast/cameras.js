(async () => {
  const get = name => document.getElementById('cam-' + name);
  const strip = get('strip'), plan = get('plan');
  const viewer = get('view'), dialog = get('dialog');
  const mark = (name, attrs, parent) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    parent.append(node);
    return node;
  };
  const response = await fetch('photos/cameras.json');
  if (!response.ok) throw Error(response.status);
  const {roof, frames} = await response.json();
  const n = frames.length;
  let selected = 0, lines = false, touch;
  const label = frame => 'Камера ' + frame.id;
  const modes = Array.from(get('modes').querySelectorAll('button'));
  const names = {shot:'Фото', model:'Модель по фото', gt:'Эталон CityGML'};
  let source = 'shot';
  function display() {
    const image = get(source);
    const ready = image.complete && image.naturalWidth > 0;
    image.style.visibility = ready ? 'visible' : 'hidden';
    get('overlay').toggleAttribute('hidden', !lines || !ready);
    get('error').hidden = ready;
    get('error').textContent = image.complete ? 'Не удалось открыть кадр' : 'Загрузка…';
    get('enlarge').setAttribute('aria-label', (dialog.open ? 'Уменьшить' : 'Увеличить') +
      ' · ' + image.alt);
  }
  function selectSource(key) {
    source = key;
    for (const button of modes) {
      const active = button.dataset.source === key;
      button.setAttribute('aria-pressed', active);
      get(button.dataset.source).hidden = !active;
    }
    display();
  }
  for (const button of modes) {
    const key = button.dataset.source;
    button.onclick = () => selectSource(key);
    get(key).onload = get(key).onerror = () => { if (key === source) display(); };
  }
  const markers = [], thumbs = [];
  let radius=30;
  const beam = angle => {
    const a = angle * Math.PI / 180;
    return [radius * Math.cos(a), radius * Math.sin(a)];
  };
  function centerThumbnail() {
    const cell = thumbs[selected];
    const bounds = cell.getBoundingClientRect();
    strip.scrollLeft += bounds.left - strip.getBoundingClientRect().left + (bounds.width - strip.clientWidth)/2;
  }
  function show(i) {
    selected = (i + n) % n;
    const frame = frames[selected];
    const {xy, angles:[left,axis,right]} = frame;
    for (const list of [markers, thumbs]) list.forEach((node,k) => {
      node.setAttribute('aria-pressed', k === selected);
      node.setAttribute('tabindex', k === selected ? '0' : '-1');
    });
    radius=frame.radius;
    get('sector').setAttribute('transform','translate('+xy+') rotate('+axis+')');
    get('fov').setAttribute('d','M0 0 L'+beam(left-axis)+' A'+radius+' '+radius+' 0 0 1 '+beam(right-axis)+' Z');
    get('sector').querySelector('line').setAttribute('x2',radius);
    get('info').textContent = 'Высота ' + frame.height.toFixed(2).replace('.',',') + ' м';
    get('count').innerHTML = label(frame)+'<span>'+(selected+1)+' из '+n+'</span>';
    get('edges').setAttribute('d', frame.edges);
    // Preload just the three matching views. Never reuse the last frame's image or edges.
    for (const key of Object.keys(names)) {
      const image = get(key);
      image.alt = names[key] + ', ' + label(frame).toLowerCase();
      image.fetchPriority = source === key ? 'high' : 'low';
      const path = 'photos/' + (key === 'shot' ? '' : key + '/') + frame.id + '.webp';
      if (image.getAttribute('src') !== path) {
        image.style.visibility = 'hidden';
        image.src = path;
      }
    }
    display();
    centerThumbnail();
    if (markers.includes(document.activeElement)) markers[selected].focus({preventScroll:true});
    else if (thumbs.includes(document.activeElement)) thumbs[selected].focus({preventScroll:true});
  }
  const shades = ['#617f9e','#456480','#63819e','#92eaff','#4c6c88','#92eaff'];
  roof.forEach((poly,i)=>mark('polygon',{points:poly.join(' '),fill:shades[i]},get('roof')));
  get('route').setAttribute('points',frames.map(f=>f.xy).join(' '));
  frames.forEach((frame,k) => {
    const g = mark('g',{transform:'translate('+frame.xy+') rotate('+frame.angles[1]+')',
      role:'button','aria-label':label(frame)},get('markers'));
    mark('title',{},g).textContent = label(frame);
    mark('circle',{r:.85,fill:'transparent'},g);
    mark('path',{class:'pointer',d:'M.48,-.27 L1.03,0 .48,.27Z'},g);
    mark('circle',{class:'dot',r:.43},g);
    g.onkeydown = e => {
      if(e.key === 'Enter' || e.key === ' '){ e.preventDefault(); show(k); }
    };
    g.addEventListener('click', e => { if(!e.detail) show(k); });
    markers.push(g);
    const thumb = document.createElement('button');
    thumb.setAttribute('aria-label',label(frame));
    thumb.innerHTML='<img width="192" height="108" src="photos/thumbs/'+frame.id+'.webp" alt=""><span>'+frame.id+'</span>';
    thumb.onclick=()=>show(k);
    strip.append(thumb);
    thumbs.push(thumb);
  });
  // Resolve close camera pairs by physical distance, independent of SVG paint order.
  plan.addEventListener('click', e => {
    if (!e.detail && e.target.closest('[role="button"]')) return;
    const p = new DOMPoint(e.clientX,e.clientY).matrixTransform(plan.getScreenCTM().inverse());
    const d = frames.map(f => Math.hypot(f.xy[0]-p.x,f.xy[1]-p.y));
    const near = Math.min(...d);
    if (near < 1.7) {
      show(d.indexOf(near));
      markers[selected].focus({preventScroll:true});
    }
  });
  get('prev').onclick=()=>show(selected-1);
  get('next').onclick=()=>show(selected+1);
  get('lines').onclick=()=>{
    lines=!lines;
    get('lines').setAttribute('aria-pressed',lines);
    display();
  };
  get('enlarge').onclick=()=>{
    if(dialog.open) return dialog.close();
    dialog.append(viewer);
    dialog.showModal();
    display();
    get('close').focus({preventScroll:true});
  };
  get('close').onclick=()=>dialog.close();
  dialog.onclick=e=>{ if(e.target===dialog) dialog.close(); };
  dialog.onclose=()=>{
    get('slot').append(viewer);
    display();
    get('enlarge').focus({preventScroll:true});
  };
  document.getElementById('cameras').addEventListener('keydown',e=>{
    if(e.metaKey||e.altKey||e.ctrlKey)return;
    if(['1','2','3'].includes(e.key))selectSource(modes[Number(e.key)-1].dataset.source);
    else if(e.key==='ArrowLeft')show(selected-1);
    else if(e.key==='ArrowRight')show(selected+1);
    else if(e.key==='Home')show(0);
    else if(e.key==='End')show(n-1);
    else return;
    e.preventDefault();
  });
  const shotButton = get('enlarge');
  shotButton.ontouchstart=e=>{touch=e.touches.length===1?e.touches[0]:null;};
  shotButton.ontouchend=e=>{
    if(!touch)return;
    const dx=e.changedTouches[0].clientX-touch.clientX,dy=e.changedTouches[0].clientY-touch.clientY;
    if(Math.abs(dx)>40&&Math.abs(dx)>Math.abs(dy)*1.4){
      if(e.cancelable)e.preventDefault();
      show(selected+(dx<0?1:-1));
    }
    touch=null;
  };
  show(0);
  new ResizeObserver(centerThumbnail).observe(strip);
})().catch(err=>{
  document.getElementById('cam-count').textContent='Обновите страницу';
  console.error(err);
});
