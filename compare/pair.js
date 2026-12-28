'use strict';
const $=id=>document.getElementById(id),key=$('top').dataset.key;
const path='pair/', labels={plain:'Без DA3',depth:'С DA3',gt:'Эталон'}, colors=['efdfc6','596f84','3c7281','935f43','4a4847','ac633c','a69b8d','96a1a4','faf6e8','be8966','293639'];
const names=['plain','depth'],classes={plain:'a',depth:'b',gt:'ref'},fmt=(x,n=2)=>Number(x).toLocaleString('ru-RU',{minimumFractionDigits:n,maximumFractionDigits:n}),pct=x=>fmt(x*100,1)+'%',clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const activate=(id,field,value)=>{for(const b of $(id).querySelectorAll('button'))b.setAttribute('aria-pressed',b.dataset[field]===value)};
const ongroup=(id,field,cb)=>$(id).querySelectorAll('button').forEach(b=>b.onclick=()=>{activate(id,field,b.dataset[field]);cb(b.dataset[field])});
const get=async(p,type='json')=>{const revision='?v=p01';
 const r=await fetch(path+p+revision);if(!r.ok)throw Error('Ошибка '+r.status+' при загрузке '+p);return r[type]()};
let d,L,methods,frame,frames,ids,subset='test',layer='plain',crop=true,layout='both',visible=['plain','depth'],orbit,photo;
const initial={barn:'0131',rein:'0379',gold:'2505'};
const bearing={barn:.57,rein:-.58,gold:-.48};
const home={barn:1.42,rein:1.85,gold:1.45};
const T=window.THREE;
// Approximate spacing in metres (median distance to the fourth neighbour).
// Use the same footprint in orbit and photo views, also for the CityGML fallback.
const referenceSpan=key==='barn'?.042:.17;
document.querySelector('.tabs [data-key="'+key+'"]').classList.add('active');
document.querySelector('.tabs .active').setAttribute('aria-current','page');
const params=new URLSearchParams(location.search);
const controlled=params.get('pair')==='weights';
let fileRigid;
const asset=m=>m==='plain'&&controlled?'control':m;
function choosePair(){
 for(const b of document.querySelectorAll('[data-pair]')){
  const on=(b.dataset.pair==='weights')===controlled;
  b.setAttribute('aria-pressed',on);
  b.onclick=()=>{
   if(on)return;
   const u=new URL(location.href);
   u.searchParams.set('pair',b.dataset.pair);
   if(gtOn)u.searchParams.set('gt',gtAmount);else u.searchParams.delete('gt');
   if(frame)u.searchParams.set('frame',frame);
   if(u.protocol!=='file:')u.hash='';
   location.assign(u.href)
  };
 }
 if(location.protocol!=='file:'){
  for(const a of document.querySelectorAll('.tabs a')){
   const href=new URL(a.href);
   href.searchParams.set('rev','p01');
   if(controlled)href.searchParams.set('pair','weights');
   a.href=href.href
  }
 }
 $('contrast').textContent=controlled?'Один агент и одни камеры. Меняется только вес измерений DA3.':'Два независимых запуска. Каждый агент восстановил камеры по своим копиям тех же фото.';
}
async function configureTrial(){
 if(d.protocol!=='independent-prospective-01')throw Error('Нет данных P01');
 if(d.metric)fileRigid=methods.plain.gt.rigid;
 if(controlled){
  const alt=await get('control.json');
  if(alt.protocol!==d.protocol||alt.key!==d.key||alt.method.sha===methods.depth.sha)throw Error('Контроль не прошёл проверку');
  labels.plain='Вес 0%';labels.depth='Вес 25%';
  for(const id of names){
   for(const b of document.querySelectorAll('[data-v="'+id+'"],[data-src="'+id+'"]'))b.textContent=labels[id];
  }
  const notes={method:'Контроль того же агента. Для параметров, скорректированных по глубине, сохранены исходные оценки по RGB и SfM. Камеры и правила построения совпадают.',limits:'Агент видел карты глубины в процессе работы. Нулевой вес отключает только их явный численный вклад.'};
  methods.plain={...methods.depth,...alt.method,notes};
  for(const [id,q] of Object.entries(frames)){
   const {iou,eroded,dilated,...cam}=q.depth;
   q.plain={...cam,...alt.frames[id]};
  }
 }
 choosePair();
}

function cityMesh(buffer,t){
 const u=new DataView(buffer),nv=u.getUint32(0,true),nt=u.getUint32(4,true),offset=8+12*nv;
 const v=new Float32Array(buffer,8,nv*3),Y=new Float32Array(nv*3),T0=t.matrix,b=t.shift;
 for(let i=0;i<nv;i++)for(let k=0;k<3;k++)Y[3*i+k]=v[3*i]*T0[0][k]+v[3*i+1]*T0[1][k]+v[3*i+2]*T0[2][k]+b[k];
 const xyz=new Float32Array(nt*9),col=new Float32Array(nt*9),pal=[[.80,.75,.65],[.34,.45,.55],[.32,.36,.41],[.24,.58,.69],[.73,.44,.29]];
 let written=0;
 const va=new T.Vector3(),vb=new T.Vector3(),vc=new T.Vector3(),normal=new T.Vector3();
 for(let i=0;i<nt;i++){
  const start=offset+16*i,kind=u.getUint8(start+12);
  if(kind===2)continue; // GroundSurface is absent from the evaluated exterior.
  const c=pal[Math.min(4,kind)],base=9*written++;
  for(let j=0;j<3;j++){
   const id=u.getUint32(start+j*4,true)*3;
   for(let k=0;k<3;k++)xyz[base+j*3+k]=Y[id+k];
  }
  T.Triangle.getNormal(va.fromArray(xyz,base),vb.fromArray(xyz,base+3),vc.fromArray(xyz,base+6),normal);
  const shade=.75+.17*Math.abs(normal.z)+.23*Math.abs(normal.y+.35*normal.x);
  for(let j=0;j<9;j++)col[base+j]=shade*c[j%3];
 }
 const g=new T.BufferGeometry();g.setAttribute('position',new T.BufferAttribute(xyz.subarray(0,written*9),3));g.setAttribute('color',new T.BufferAttribute(col.subarray(0,written*9),3));return g
}
function controls(){
 const pp=x=>(x>0?'+':'')+fmt(x,3).replace('-','−');
 const c=d.direct,delta=c.iou,views=c.ids.length;
 $('direct').textContent='При переходе от веса 0% к 25% в одной модели IoU изменился на '+pp(delta.median_pp)+' п. п. по медиане парных разностей. Улучшение на '+delta.positive+' из '+views+' снимков, ухудшение на '+delta.negative+', без изменений на '+delta.ties+'.';
 $('sensitivity').querySelector('tbody').innerHTML=[['Вес 25% − 0%',c],['Два агента',d.paired]].map(([title,entry])=>
  '<tr><th scope="row">'+title+'</th>'+['eroded','iou','dilated'].map(k=>'<td>'+pp(entry[k].median_pp)+'</td>').join('')+'</tr>').join('');
 const loo=delta.leave_one_out_pp;
 $('jackknife').textContent='В таблице все величины в п. п. Если по очереди исключать по одному снимку, медиана для поправок DA3 лежит в пределах от '+pp(Math.min(...loo))+' до '+pp(Math.max(...loo))+' п. п.';
 if(!d.metric)return;
 const e=d.evaluation,zero=c.gt_zero_weight,gt=methods.depth.gt;
 $('surface-check').hidden=false;
 $('surface-check').textContent='Для той же модели F1 при 10 см с весами 0% и 25% составил '+pct(zero.f1_10cm)+' и '+pct(gt.f1_10cm)+'. При допуске 1% длины — '+pct(zero.f1)+' и '+pct(gt.f1)+'. Каждый вариант совмещён отдельно с тем же эталоном, масштаб сохранён.';
 const before=names.map(k=>pct(methods[k].gt.registration.two_start.f1_10cm));
 const diff=Math.max(...names.map(k=>{const a=methods[k].gt;return Math.abs(a.f1_10cm-a.half_density.f1_10cm)}));
 $('self-test').textContent='Контроль на одной и той же эталонной поверхности при 10 см дал '+fmt(e.sparse_self.f1_10cm*100,2)+'% для двух непересекающихся выборок по 50 тысяч точек и '+fmt(e.dense_self.f1_10cm*100,2)+'% при поиске по отдельной плотной выборке. Если проредить опорные точки вдвое, F1 двух моделей при 10 см изменится максимум на '+fmt(100*diff,2)+' п. п. При двух исходных положениях ICP F1 при 10 см составлял '+before[0]+' («'+labels.plain+'») и '+before[1]+' («'+labels.depth+'»). В таблице приведён результат с дополнительными стартами по углам коробки. Выбор сделан по расстояниям при совмещении, без доступа к итоговому F1.';
}

function numbers(){
 controls();
 const A=methods.plain,B=methods.depth,units=d.metric?' м':'';
 const rows=[
 ['Силуэт, IoU',fmt(A.iou*100,2)+'%',fmt(B.iou*100,2)+'%'],
 ...[0,1,2].map((j)=>[['Длина','Ширина','Высота'][j],...[A,B].map(a=>fmt(a.dims[j],d.metric?2:3)+units)]),
 ['Камеры',...[A,B].map(a=>a.train+' из '+d.counts[0])]];
 if(d.metric){
  rows.push(['F1 при '+fmt(L,1)+' см',...[A,B].map(a=>pct(a.gt.f1))]);
  rows.push(['F1 при 10 см',...[A,B].map(a=>pct(a.gt.f1_10cm))]);
  rows.push(['До эталона¹',...[A,B].map(a=>fmt(a.gt.median*100,1)+' см')]);
 }
 const row=(v,tag)=>'<tr>'+v.map(c=>'<'+tag+'>'+c+'</'+tag+'>').join('')+'</tr>';
 const a='<span class="a">'+labels.plain+'</span>',b='<span class="b">'+labels.depth+'</span>';
 const render=()=>{
  const narrow=matchMedia('(max-width:575px)').matches;
  $('numbers').querySelector('thead').innerHTML=row(narrow?['Показатель',a,b]:['Модель',...rows.map(x=>x[0])],'th');
  $('numbers').querySelector('tbody').innerHTML=(narrow?rows:[ [a,...rows.map(x=>x[1])],[b,...rows.map(x=>x[2])] ]).map(x=>row(x,'td')).join('');
 };
 render();matchMedia('(max-width:575px)').addEventListener('change',render);
 $('scale').textContent=(d.metric?'Размер для масштаба задан по GT и равен '+fmt(L,3)+' м. F1 оценивает внешнюю форму после совмещения по GT. Допуски — 1% длины и 10 см. ¹ Медиана расстояния от модели до эталона после жёсткого совмещения.':'Масштаб условный. У основных моделей длинная сторона в плане принята за 1. Высота включает выступы над крышей. Независимого 3D-эталона нет, доступны только пропорции и проверка по фото.')+' Для IoU размечено '+A.tested+' из '+d.counts[1]+' отложенных кадров.';
 names.forEach(m=>{
  const el=document.createElement('article');
  el.innerHTML='<h3 class="'+classes[m]+'">'+labels[m]+'</h3><p></p><p></p>';
  const notes=methods[m].notes||{};
  el.children[1].textContent=notes.method||'';
  el.children[2].textContent=notes.limits||'';
  $('notes').appendChild(el)
 });
 $('explain').textContent='Жёлтым показана разметка силуэта, штриховкой — исключённые участки. Проверочные камеры локализованы по фото без доступа к разметке. На плане выберите точку, чтобы увидеть ракурс. Камеры на плане относятся к выбранной модели.';
}
function decode(buffer,gt){
 const g=new T.BufferGeometry();
 if(gt){
  const a=new Float32Array(buffer),c=new Float32Array(a.length);
  for(let j=0;j<a.length;j+=3){
   const h=clamp(a[j+2]/L*2.1,0,1);
   c[j]=.19+h*.45;c[j+1]=.58+h*.34;c[j+2]=.61+h*.19;
  }
  g.setAttribute('position',new T.BufferAttribute(a,3));g.setAttribute('color',new T.BufferAttribute(c,3));return g;
 }
 const [n,m]=new Uint32Array(buffer,0,2),v=new Float32Array(buffer,8,n*3),f=new Uint32Array(buffer,8+n*12,m*3),mat=new Uint8Array(buffer,8+(n+m)*12,m);
 const pos=new Float32Array(9*m),rgb=new Float32Array(9*m);
 const palette=colors.map(s=>s.match(/../g).map(p=>parseInt(p,16)/255));
 const A=new T.Vector3(),B=new T.Vector3(),C=new T.Vector3(),norm=new T.Vector3(),light=new T.Vector3(.34,-.61,.72).normalize();
 for(let i=0;i<m;i++){
  A.fromArray(v,f[3*i]*3);B.fromArray(v,f[3*i+1]*3);C.fromArray(v,f[3*i+2]*3);
  T.Triangle.getNormal(A,B,C,norm);
  if(norm.z<-.2||Math.abs(norm.z)<.2&&norm.dot(A)<0)norm.negate();
  const shade=.84+.19*norm.dot(light)+.05*norm.z, col=palette[mat[i]];
  for(let j=0;j<3;j++)for(let k=0;k<3;k++){pos[i*9+j*3+k]=v[f[3*i+j]*3+k];rgb[i*9+j*3+k]=col[k]*shade}
 }
 g.setAttribute('position',new T.BufferAttribute(pos,3));g.setAttribute('color',new T.BufferAttribute(rgb,3));return g;
}
// The reference files are already in the plain model's display coordinates.
// In the evaluator, rot(a) acts on column vectors as a Three.js rotation by -a.
// Both ICP fits map a frozen model into the same reference frame.
function referenceTransforms(){
 const toGT=m=>{
  const [a,x,y,z]=methods[m].gt.rigid;
  return new T.Matrix4().makeRotationZ(-a).setPosition(x,y,z);
 };
 const plain=toGT('plain');
 if(controlled){
  // Reference files are stored in the RGB agent's coordinates. Rebase to the
  // control's frame, once, for the standalone GT scene and both overlays.
  const [a,x,y,z]=fileRigid;
  const fromFile=new T.Matrix4().makeRotationZ(-a).setPosition(x,y,z);
  geo.gt.applyMatrix4(plain.clone().invert().multiply(fromFile));
 }
 return {plain:new T.Matrix4(),depth:toGT('depth').invert().multiply(plain)};
}

// Draw only the nearest GT samples to their own depth buffer. Blend the resulting
// image once so overlapping triangles/points cannot change the slider's opacity.
function referencePass(renderer,source){
 const target=new T.WebGLRenderTarget(1,1,{depthBuffer:true,stencilBuffer:false});
 const viewport=new T.Vector4(),reference=new T.Scene(),item=source.clone();
 item.matrixAutoUpdate=false;
 item.visible=true;
 reference.add(item);
 const screen=new T.Scene(),screenCamera=new T.Camera();
 const shader=new T.ShaderMaterial({
  uniforms:{image:{value:target.texture},amount:{value:1}},
  vertexShader:`varying vec2 pos;
   void main(){pos=uv;gl_Position=vec4(position.xy,0.,1.);}`,
  fragmentShader:`uniform sampler2D image; uniform float amount; varying vec2 pos;
   void main(){
    vec4 s=texture2D(image,pos);
    float light=dot(s.rgb,vec3(.2126,.7152,.0722));
    vec3 tint=mix(vec3(.01,.28,.29),vec3(.24,1.,.82),smoothstep(.10,.85,light));
    gl_FragColor=vec4(tint,s.a*amount);
   }`,
  depthTest:false,depthWrite:false,transparent:true
 });
 const quad=new T.Mesh(new T.PlaneGeometry(2,2),shader);
 quad.frustumCulled=false;
 screen.add(quad);
 return (m,cam)=>{
  if(!gtOn||gtAmount===0||!gtTransforms[m])return;
  renderer.getViewport(viewport);
  const ratio=renderer.getPixelRatio();
  // For odd widths the two halves differ by one pixel. Keep the buffer stable.
  const width=renderer===orbit?renderer.domElement.width/visible.length:viewport.z*ratio;
  target.setSize(Math.max(1,Math.round(width)),Math.max(1,Math.floor(viewport.w*ratio)));
  item.matrix.copy(gtTransforms[m]);
  item.matrixWorldNeedsUpdate=true;
  renderer.setRenderTarget(target);
  renderer.render(reference,cam);
  renderer.setRenderTarget(null);
  // Switching back restores the viewport and scissor for this half of the deck.
  shader.uniforms.amount.value=gtAmount/100;
  renderer.autoClear=false;
  renderer.render(screen,screenCamera);
  renderer.autoClear=true;
 };
}

let gtTransforms,orbitGT,photoGT,gtOn=false,gtAmount=55,gtFrame=0;
const gtControls=[...document.querySelectorAll('.gt-controls')];
function syncGT(){
 for(const control of gtControls){
  const view=control.dataset.gt;
  const available=view==='orbit'?layout!=='gt':names.includes(layer);
  const check=$(view+'-gt'),range=$(view+'-opacity');
  check.disabled=range.disabled=!available;
  check.checked=gtOn&&available;
  range.value=gtAmount;
  range.setAttribute('aria-valuetext',gtAmount+'%');
  control.querySelector('output').value=gtAmount+'%';
 }
}
function setupGT(){
 if(!d.metric||!gtControls.length)return;
 gtTransforms=referenceTransforms();
 const initial=new URLSearchParams(location.search).get('gt');
 if(initial!==null&&/^\d{1,3}$/.test(initial)){
  gtAmount=clamp(Number(initial),0,100);
  gtOn=true;
 }
 function refresh(){
  syncGT();
  if(!gtFrame)gtFrame=requestAnimationFrame(()=>{
   gtFrame=0;
   draw();
   photo.paint();
  });
 }
 for(const control of gtControls){
  const view=control.dataset.gt,check=$(view+'-gt'),range=$(view+'-opacity');
  check.onchange=()=>{
   gtOn=check.checked;
   if(gtOn&&gtAmount===0)gtAmount=55;
   refresh();
  };
  range.oninput=()=>{
   gtOn=true;
   gtAmount=Number(range.value);
   refresh();
  };
 }
 syncGT();
}

const geo={},scenes={},camMarks={},grids={},outlines={},solids={},clouds={};
let pointMode=false;
async function togglePoints(){
 if($('points').checked&&!clouds.plain){
  $('points').disabled=true;
  $('hint').classList.add('notice');
  $('hint').textContent='Загрузка точек…';
  try{
   const datasets=await Promise.all(names.map(m=>get(asset(m)+'-points.bin','arrayBuffer')));
   for(let a=0;a<2;a++){
    const m=names[a],buf=datasets[a],n=buf.byteLength/10,pos=new Float32Array(n*3),color=new Float32Array(n*3),v=new DataView(buf);
    for(let i=0;i<n;i++)for(let j=0;j<3;j++){
      pos[i*3+j]=v.getInt16(i*10+j*2,true)*L/24000;
      color[i*3+j]=.12+.88*v.getUint8(i*10+6+j)/255;
    }
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.BufferAttribute(pos,3));g.setAttribute('color',new T.BufferAttribute(color,3));
    const obj=new T.Points(g,new T.PointsMaterial({size:m==='plain'?3.3:1.9,vertexColors:true,sizeAttenuation:false}));
    clouds[m]=obj;scenes[m].add(obj)
   }
  }catch(e){$('points').checked=false;$('hint').textContent='Облако точек недоступно.';return}
  finally{$('points').disabled=false}
 }
 $('hint').classList.remove('notice');
 pointMode=$('points').checked;
 $('line').disabled=pointMode;
 $('hint').textContent=pointMode?'Точки в окрестности здания.':'Общие ракурс и масштаб.';
 changeLayout(layout);
}
function scene(m){
 const S=new T.Scene();scenes[m]=S;
 let item;
 if(m==='gt'&&key==='gold'&&!geo[m].userData.asPoints)item=new T.Mesh(geo[m],new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide}));
 else if(m==='gt')item=new T.Points(geo[m],new T.PointsMaterial({size:1.9,vertexColors:true,sizeAttenuation:false}));
 else{
  item=new T.Mesh(geo[m],new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));
  const edge=new T.EdgesGeometry(geo[m],28);
  outlines[m]=new T.LineSegments(edge,new T.LineBasicMaterial({transparent:true,color:0x0b1724,opacity:.23}));
  S.add(outlines[m]);
 }
 solids[m]=item;S.add(item);
 const size=d.metric?(L<30?1:4):.1;
 const grid=grids[m]=new T.GridHelper(size*60,60,0x56718c,0x415c74);
 // Put the grid below both registered references, including low-lying façades.
 grid.rotation.x=Math.PI/2;grid.position.z=gridBase;grid.material.transparent=true;grid.material.opacity=.37;S.add(grid);
 const tr=Object.entries(frames).filter(([i,q])=>q[m==='gt'?'plain':m]).map(([i,q])=>q[m==='gt'?'plain':m].C);
 const cr=new T.BufferGeometry().setFromPoints(tr.map(p=>new T.Vector3(...p)));
 camMarks[m]=new T.Points(cr,new T.PointsMaterial({color:0xffcc76,size:5,sizeAttenuation:false}));S.add(camMarks[m]);
}
const camera=new T.OrthographicCamera(-1,1,1,-1,.001,5000);
camera.up.set(0,0,1);
let yaw=bearing[key],pitch=key==='gold'?.46:.37,zoom=1,angle='iso',pan=new T.Vector3(),pointers=new Map();
function draw(){
 if(!orbit)return;
 const stage=$('deck'),w=stage.clientWidth,h=stage.clientHeight;
 if(!w||!h)return;
 if(orbit.domElement.width!==Math.floor(w*orbit.getPixelRatio())||orbit.domElement.height!==Math.floor(h*orbit.getPixelRatio()))orbit.setSize(w,h,false);
 orbit.setScissorTest(true);
 const cos=Math.cos(pitch),aim=new T.Vector3(0,0,L*(methods.plain.dims[2]+methods.depth.dims[2])/(4*L)).add(pan);

 const maxZ=Math.max(...names.map(m=>methods[m].dims[2]));
 const clearance=Math.max(0,-gridBase-.004*L);

 const focus=angle==='top'?1.14*L:(angle==='front'?1.16*L:home[key]*L);
 for(const [i,m] of visible.entries()){
  const x=Math.floor(i*w/visible.length),dx=Math.floor((i+1)*w/visible.length)-x;
  const margin=key==='rein'?1.55:key==='gold'?1.19:1.06;
  const extent=Math.max(focus,(angle==='front'?(maxZ+2*clearance)*1.24:L*margin)*dx/h)/zoom;
  if(solids.gt?.isPoints)solids.gt.material.size=clamp(referenceSpan*dx/extent,1.8,13);
  camera.left=-extent/2;camera.right=extent/2;camera.top=extent*h/dx/2;camera.bottom=-camera.top;
  camera.position.set(Math.sin(yaw)*cos,-Math.cos(yaw)*cos,Math.sin(pitch)).multiplyScalar(25*L).add(aim);
  camera.lookAt(aim);camera.updateProjectionMatrix();
  grids[m].visible=$('grid').checked;camMarks[m].visible=$('cams').checked;
  if(outlines[m]){
   solids[m].visible=!pointMode;
   if(clouds[m])clouds[m].visible=pointMode;
   outlines[m].visible=!pointMode;
   outlines[m].material.opacity=$('line').checked?.76:.16;
  }
  orbit.setViewport(x,0,dx,h);orbit.setScissor(x,0,dx,h);orbit.render(scenes[m],camera);
  if(orbitGT)orbitGT(m,camera);
 }
 orbit.setScissorTest(false)
}
function changeLayout(v){
 $('hint').classList.remove('notice');
 layout=v;visible=v==='both'?names:[v];
 $('deck').classList.toggle('single',v!=='both');
 document.querySelector('.names').innerHTML=visible.map(m=>'<span class="badge '+classes[m]+'">'+(m==='gt'?(key==='barn'?'Лазерный скан':'Поверхность CityGML'):pointMode?(m==='plain'?'SfM':'DA3 + SfM')+' · '+fmt(methods[m].cloud.display,0):labels[m])+'</span>').join('');
 $('points').disabled=v==='gt';
 $('hint').textContent=v==='gt'?'После жёсткого совмещения.':pointMode?'Точки в окрестности здания.':'Общие ракурс и масштаб.';
 $('line').disabled=v==='gt'||pointMode;
 syncGT();
 if(v!=='both')changeLayer(v);
 else if(layer==='gt')changeLayer('plain');
 draw();
}
function view(v){
 angle=v;zoom=1;pan.set(0,0,0);yaw=v==='iso'?bearing[key]:0;pitch=v==='top'?Math.PI*.5-.00001:v==='front'?.012:key==='gold'?.46:.37;
 activate('angles','angle',v);draw()
}
function magnify(a){zoom=clamp(zoom*a,.08,9);draw()}
function rotate(dx,dy){yaw-=dx*.009;pitch=clamp(pitch+dy*.009,-.26,1.57078);angle='';activate('angles','angle','');draw()}
let gridBase=0;
function setupOrbit(){
 if(geo.gt)geo.gt.computeBoundingBox();
 gridBase=Math.min(0,...names.map(m=>
  geo.gt?geo.gt.boundingBox.min.z+(gtTransforms?.[m].elements[14]||0):0
 ))-.004*L;
 orbit=new T.WebGLRenderer({canvas:$('orbit'),alpha:true,antialias:true,preserveDrawingBuffer:true});
 orbit.setPixelRatio(Math.min(2,devicePixelRatio||1));
 for(const m of Object.keys(geo))scene(m);
 if(gtTransforms)orbitGT=referencePass(orbit,solids.gt);
 const el=$('orbit');
 el.onpointerdown=e=>{el.setPointerCapture(e.pointerId);pointers.set(e.pointerId,e)};
 el.onpointerup=el.onpointercancel=el.onlostpointercapture=e=>pointers.delete(e.pointerId);
 el.oncontextmenu=e=>e.preventDefault();
 el.onpointermove=e=>{
  const prev=pointers.get(e.pointerId);if(!prev)return;
  const dx=e.clientX-prev.clientX,dy=e.clientY-prev.clientY;
  pointers.set(e.pointerId,e);
  if(pointers.size===2){
   const q=[...pointers.values()].find(v=>v.pointerId!==e.pointerId);
   const dist=p=>Math.max(Math.hypot(q.clientX-p.clientX,q.clientY-p.clientY),1);
   magnify(dist(e)/dist(prev))
  }else if(e.shiftKey||e.buttons===2){
   const s=2*camera.top/el.clientHeight;
   pan.addScaledVector(new T.Vector3().setFromMatrixColumn(camera.matrixWorld,0),-s*dx).addScaledVector(new T.Vector3().setFromMatrixColumn(camera.matrixWorld,1),s*dy);draw()
  }else rotate(dx,dy)
 };
 el.addEventListener('wheel',e=>{e.preventDefault();magnify(Math.exp(-.0016*e.deltaY))},{passive:false});
 el.onkeydown=e=>{const mv={ArrowLeft:[12,0],ArrowRight:[-12,0],ArrowDown:[0,-12],ArrowUp:[0,12]};if(mv[e.key])rotate(...mv[e.key]);else if(e.key==='+')magnify(1.2);else if(e.key==='-')magnify(1/1.2);else return;e.preventDefault()};
 $('plus').onclick=()=>magnify(1.25);$('minus').onclick=()=>magnify(.8);
 $('grid').onchange=$('line').onchange=draw; $('points').onchange=togglePoints;
 $('cams').onchange=()=>{if($('cams').checked){const dist=Math.max(...Object.values(frames).filter(x=>x.plain).map(x=>Math.hypot(...x.plain.C)));zoom=clamp(L/(2*dist),.04,.75)}else zoom=1;draw()};
 const expand=b=>{$('workspace').classList.toggle('big',b);$('collapse').hidden=!b;draw()};
 $('expand').onclick=()=>expand(true);$('collapse').onclick=()=>expand(false);
 addEventListener('keydown',e=>{if(e.key==='Escape'&&$('workspace').classList.contains('big'))expand(false)});
 ongroup('angles','angle',view);ongroup('layout','v',changeLayout);
 $('reset').onclick=()=>{$('cams').checked=false;view('iso')};
 new ResizeObserver(draw).observe($('deck'));draw();$('spinHelp').hidden=true;
}
const pictureObjects={};
function setupProjection(){
 photo=new T.WebGLRenderer({canvas:$('overlay'),alpha:true,antialias:true,preserveDrawingBuffer:true});
 const cam=new T.Camera(),scene=new T.Scene();
 for(const m of Object.keys(geo)){
  const uniforms={alpha:{value:1},orientation:{value:new T.Matrix3()},centre:{value:new T.Vector3()},lens:{value:new T.Vector4()},size:{value:new T.Vector2()},unit:{value:L},pointSpan:{value:referenceSpan}};
  const mat=new T.ShaderMaterial({vertexColors:true,uniforms,side:T.DoubleSide,
   vertexShader:'uniform mat3 orientation;uniform vec3 centre; uniform vec4 lens;uniform vec2 size;uniform float unit; uniform float pointSpan; varying vec3 shade; void main(){vec3 world=(modelMatrix*vec4(position,1.)).xyz;vec3 p=orientation*(world-centre);vec2 uv=p.xy/max(p.z,0.0001);vec2 xy=(uv*(1.0+lens.w*dot(uv,uv))*lens.x+lens.yz)/size; gl_Position=vec4((xy*2.-1.)*vec2(1.,-1.)*p.z,p.z-unit*.004,p.z);gl_PointSize=clamp(pointSpan*lens.x/max(p.z,0.0001),1.8,13.);shade=color;}',
   fragmentShader:'uniform float alpha;varying vec3 shade;void main(){gl_FragColor=vec4(shade*alpha,alpha);}'});
  const obj=m==='gt'&&(key!=='gold'||geo[m].userData.asPoints)?new T.Points(geo[m],mat):new T.Mesh(geo[m],mat);
  obj.frustumCulled=false;pictureObjects[m]=obj;scene.add(obj)
 }
 for(const m of Object.keys(pictureObjects))pictureObjects[m].visible=false;
 if(gtTransforms)photoGT=referencePass(photo,pictureObjects.gt);
 photo.paint=()=>{
  const m=layer==='depth'?'depth':'plain',pose=frames[frame][m],el=$('overlay');
  for(const k of Object.keys(pictureObjects))pictureObjects[k].visible=k===layer;
  if(layer==='rgb'||!pose){el.hidden=true;return}
  const [f,cx,cy,k,w,h]=methods[m].cam;
  // Project both layers with this model's camera and distortion. Opacity of the
  // model and of GT are independent, including when the model is fully hidden.
  const project=(id,alpha)=>{
   const u=pictureObjects[id].material.uniforms;
   u.orientation.value.set(...pose.R);u.centre.value.set(...pose.C);
   u.lens.value.set(f,cx,cy,k);u.size.value.set(w,h);
   u.alpha.value=alpha;
  };
  project(layer,Number($('blend').value)/100);
  el.hidden=false;
  if(el.width!==w||el.height!==h)photo.setSize(w,h,false);
  photo.render(scene,cam);
  if(photoGT&&layer!=='gt'&&gtOn){
   project('gt',1);
   photoGT(m,cam);
  }
 }
}
// A registered camera can see only the surroundings. Projection boxes are
// clipped to the original image bounds before they reach the viewer.
function projectionState(m){
 const box=frames[frame][m]?.box;
 if(!box)return 'outside';
 const [[x,y],[X,Y]]=box,[,,,,w,h]=methods[m].cam;
 if(X<=x||Y<=y)return 'outside';
 if(x<=0||y<=0||X>=w||Y>=h)return X-x<=8||Y-y<=8?'sliver':'partial';
 return 'inside';
}
function fitPhoto(){
 const box=$('photo'),w=box.clientWidth,h=box.clientHeight;
 if(!frame||!w||!h)return;
 const [,,,k,W,H]=methods.plain.cam;
 // Keep the crop stable when switching models, even if the outlines differ.
 const boxes=names.filter(m=>['inside','partial'].includes(projectionState(m))).map(m=>frames[frame][m].box);
 let [x,y,X,Y]=[0,0,W,H];
 if(boxes.length){
  x=Math.min(...boxes.map(r=>r[0][0]));y=Math.min(...boxes.map(r=>r[0][1]));
  X=Math.max(...boxes.map(r=>r[1][0]));Y=Math.max(...boxes.map(r=>r[1][1]));
 }
 const s0=Math.min(w/W,h/H);
 const z=Math.max(s0,Math.min(.82*w/(X-x),.81*h/(Y-y),s0*6));
 const s=crop?z:s0;
 const offset=(v,u,t)=>s*v<=u?(u-s*v)/2:clamp(u/2-s*t,u-v*s,0);
 Object.assign($('crop').style,{width:W*s+'px',height:H*s+'px',left:offset(W,w,(x+X)/2)+'px',top:offset(H,h,(y+Y)/2)+'px'});
 $('uncrop').hidden=z/s0<1.04;
 $('uncrop').textContent=crop?'Весь кадр':'К зданию';
}
function polygon(){
 const [,,,,w,h]=methods.plain.cam,g=$('annotation'),p=d.labels[Number(frame)];
 g.setAttribute('viewBox','0 0 '+w+' '+h);g.setAttribute('preserveAspectRatio','none');
 $('ann').hidden=!p;g.hidden=!p||!$('marks').checked;
 g.style.display=p&&$('marks').checked?'block':'none';
 if(!p)return;
 g.innerHTML='<defs><pattern id="hatch" width="9" height="9" patternUnits="userSpaceOnUse" patternTransform="rotate(40)"><rect width="2" height="9" fill="#f5d876" opacity=".55"/></pattern></defs><polygon points="'+p.polygon.map(a=>a.join(',')).join(' ')+'" fill="none" stroke="#ffdf5a" stroke-width="2" vector-effect="non-scaling-stroke"/>'+p.ignore.map(a=>'<polygon points="'+a.map(b=>b.join(',')).join(' ')+'" fill="url(#hatch)"/>').join('');
}
function plan(){
 const m=layer==='depth'?'depth':'plain',p=frames[frame][m];
 const pts=Object.entries(frames).filter(([n,q])=>q[m]);
 const sx=Math.max(...pts.map(([i,q])=>Math.abs(q[m].C[0]))),sy=Math.max(...pts.map(([i,q])=>Math.abs(q[m].C[1])));
 const scale=Math.min(151/sx,77/sy),dims=methods[m].dims;
 const loc=c=>[170+c[0]*scale,92-c[1]*scale];
 let items='<path d="M170 6V178 M9 92H331" stroke="#344455" stroke-dasharray="3 4"/>';
 items+='<rect x="'+(170-scale*dims[0]/2)+'" y="'+(92-scale*dims[1]/2)+'" width="'+scale*dims[0]+'" height="'+scale*dims[1]+'" fill="#44647e" stroke="#91c6e4" stroke-width="1"/>';
 if(p){
  const [x,y]=loc(p.C);
  items+='<line x1="'+x+'" y1="'+y+'" x2="170" y2="92" stroke="#ecbd8a" stroke-dasharray="4 3"/>';
 }
 pts.sort(([a],[b])=>a===frame?1:b===frame?-1:0);
 for(const [id,q] of pts){
  const [x,y]=loc(q[m].C),selected=id===frame;
  items+='<g role="button" tabindex="0" aria-label="Кадр '+id+'" data-camera="'+id+'" transform="translate('+x+','+y+')"><title>Кадр '+id+'</title><circle r="6" fill="transparent"/><circle class="dot" r="'+(selected?5.3:q.test?3.4:2.5)+'" fill="'+(selected?'#ffbe7b':q.test?'#83d1ff':'#8698ac')+'" stroke="'+(selected?'#ffebd6':'#13202e')+'"/></g>'
 }
 $('plan').innerHTML=items;
 $('plan').querySelectorAll('g').forEach(g=>{
  g.onclick=()=>{const id=g.dataset.camera;selectSet(frames[id].test?'test':'train',id)};
  g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();g.onclick()}};
 });
 const isTest=frames[frame].test;
 $('pose').textContent=!p?'Эта камера не зарегистрирована.':isTest?'PnP · '+fmt(p.inliers,0)+' опорных точек. Медиана ошибки '+fmt(p.median)+' px.':'Рабочая камера COLMAP. Кадр использован при построении модели.';
 const state=projectionState(m),notice=$('outside');
 const message={outside:'Проекция здания за границами снимка.',sliver:'В кадр попал только край проекции здания.',partial:'Часть здания за границами снимка.'}[state];
 if(p&&message)$('pose').textContent+=' '+message;
 notice.hidden=!p||!names.includes(layer)||!['outside','sliver'].includes(state);
 notice.textContent=notice.hidden?'':message;
}
function changeLayer(m){
 layer=m;activate('layer','src',m);syncGT();
 $('fade').hidden=m==='rgb';
 $('fade').firstChild.textContent=m==='gt'?'Эталон ':'Модель ';
 $('blend').setAttribute('aria-label',m==='gt'?'Непрозрачность эталона':'Непрозрачность модели');
 if(m!=='rgb'&&$('blend').value==='0')$('blend').value='64';
 photo.paint();plan()
}
function pick(id){
 frame=id;const q=frames[id];$('caption').textContent='Кадр '+id;
 $('rgb').src=path+id+'.webp';
 $('rgb').alt='Исходный снимок '+id;$('photoError').hidden=true;
 const mask=d.labels[Number(frame)];
 $('iou').innerHTML=mask?'<small>Совпадение силуэта · IoU</small>'+names.map(m=>'<div><span class="'+classes[m]+'">'+labels[m]+'</span><b>'+(typeof q[m]?.iou==='number'?fmt(q[m].iou*100,2)+'%':'—')+'</b></div>').join(''):'<p class="aside">'+(q.test?'Недостаточно видимых границ здания. Снимок не участвует в расчёте IoU.':'Этот кадр использован для реконструкции. IoU измеряется на отложенных снимках.')+'</p>';
 if(mask){
  const zero=d.direct.zero_weight[id+'.jpg'].iou;
  const effect=(q.depth.iou-zero)*100;
  const p=document.createElement('p');p.className='aside';
  p.textContent='Изменение IoU от поправок DA3 в одной модели '+(effect>0?'+':'')+fmt(effect,3).replace('-','−')+' п. п.';
  $('iou').append(p);
 }
 const strip=$('strip');
 strip.querySelectorAll('button').forEach(b=>{
  const sel=b.textContent===id;b.setAttribute('aria-pressed',sel);
  if(sel){const off=b.getBoundingClientRect().top-strip.getBoundingClientRect().top;if(off<0||off>strip.clientHeight-b.offsetHeight)strip.scrollTop+=off}
 });
 polygon();fitPhoto();photo.paint();plan()
}
function selectSet(s,preferred){
 subset=s;activate('subset','set',s);
 ids=Object.keys(frames).filter(i=>frames[i].test===(s==='test')).sort();
 const strip=$('strip');strip.replaceChildren();
 for(const id of ids){
  const b=document.createElement('button');b.textContent=id;b.onclick=()=>pick(id);strip.appendChild(b)
 }
 pick(preferred||(s==='test'?initial[key]:{barn:'0127',rein:'0381',gold:'1881'}[key]))
}
function setupPhotos(){
 $('rgb').onerror=()=>{$('photoError').hidden=false};
 let pending=0;
 $('blend').oninput=()=>{
  if(!pending)pending=requestAnimationFrame(()=>{pending=0;photo.paint()});
 };
 $('marks').onchange=polygon;
 $('prev').onclick=()=>pick(ids[(ids.indexOf(frame)-1+ids.length)%ids.length]);
 $('next').onclick=()=>pick(ids[(ids.indexOf(frame)+1)%ids.length]);
 $('uncrop').onclick=()=>{crop=!crop;fitPhoto()};
 ongroup('subset','set',s=>selectSet(s));ongroup('layer','src',changeLayer);
 const original=document.querySelector('.left'),dlg=$('modal');
 $('pop').onclick=()=>{$('large').append(...original.children);dlg.showModal();fitPhoto()};
 $('done').onclick=()=>dlg.close();
 dlg.onclose=()=>{original.append(...$('large').children);fitPhoto()};
 document.addEventListener('keydown',e=>{
  if(e.target===$('orbit')||e.target.tagName==='INPUT')return;
  if(e.key==='ArrowLeft')$('prev').click();if(e.key==='ArrowRight')$('next').click();
  if(['1','2','3','4'].includes(e.key))$('layer').querySelectorAll('button')[Number(e.key)-1]?.click()
 });
 new ResizeObserver(fitPhoto).observe($('photo'));selectSet('test')
}
(async()=>{
 d=await get('data.json');L=d.length;methods=d.methods;frames=d.frames;
 await configureTrial();numbers();
 await Promise.all([...names,...(d.metric?['gt']:[])].map(async m=>{if(m==='gt'&&key==='gold'){
   try{
    const [resp,matrix]=await Promise.all([fetch('reference.bin'),get('city.json')]);
    if(!resp.ok)throw Error('CityGML '+resp.status);
    geo[m]=cityMesh(await resp.arrayBuffer(),matrix)
   }catch(e){console.warn(e);geo[m]=decode(await get('gt.bin','arrayBuffer'),true);geo[m].userData.asPoints=true}
  }else geo[m]=decode(await get(asset(m)+'.bin','arrayBuffer'),m==='gt')}));
 setupGT();setupOrbit();setupProjection();setupPhotos();changeLayout('both');
 const requested=params.get('frame');
 if(requested&&Object.hasOwn(frames,requested))selectSet(frames[requested].test?'test':'train',requested);
 const pref=params.get('view');
 if(pref==='da3')changeLayer('depth');
})().catch(e=>{$('spinHelp').hidden=false;$('spinHelp').textContent='Не удалось загрузить 3D. Модели можно скачать внизу страницы.';console.error(e)});
