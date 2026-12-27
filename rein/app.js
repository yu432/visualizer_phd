const el=id=>document.getElementById(id),num=(n,k=2)=>n.toFixed(k).replace('.',','),med=a=>{a=a.slice().sort((a,b)=>a-b);return (a[(a.length-1)>>1]+a[a.length>>1])/2},btn=(where,text,click)=>{let b=document.createElement('button');b.textContent=text;b.onclick=click;el(where).appendChild(b);return b}
let current
function blend(){el('modelOverlay').style.opacity=el('blend').value/100}
el('blend').oninput=blend;el('onlyMesh').onclick=()=>{el('blend').value=100;blend()};el('onlyRgb').onclick=()=>{el('blend').value=0;blend()}
function pins(){
 let g=el('pinmap').getContext('2d');g.clearRect(0,0,912,912)
 if(!el('pins').checked||!current.marks)return
 for(let [_,x,y,X,Y] of current.marks){
  g.beginPath();g.arc(x,y,11,0,Math.PI*2);g.lineWidth=7;g.strokeStyle='#14262d';g.stroke();g.lineWidth=4;g.strokeStyle='#ffdd59';g.stroke()
  g.beginPath();g.moveTo(X-8,Y);g.lineTo(X+8,Y);g.moveTo(X,Y-8);g.lineTo(X,Y+8);g.lineWidth=7;g.strokeStyle='#13272e';g.stroke();g.lineWidth=4;g.strokeStyle='#4ef8e5';g.stroke()
 }
}
function show(a){
 current=a;el('rgb').src=a.rgb;el('modelOverlay').src=a.model;el('cam').textContent='DJI 0'+a.frame+'  /  '+(a.marks?'проверка':'построение')
 document.querySelectorAll('#views button').forEach(b=>b.classList.toggle('on',b.textContent==a.frame))
 el('err').textContent=a.marks?'Наблюдений — '+a.marks.length+'. Медиана — '+num(med(a.marks.map(x=>x[5])))+' px. '+(el('pins').checked?'Жёлтые кольца отмечают разметку, бирюзовые крестики — проекцию.':'Передвигайте ползунок, чтобы сопоставить модель и фото.'):'Этот ракурс использован для построения. В итоговую оценку он не входит.'
 pins()
}
function list(){
 let test=el('which').value==='test',a=pics.filter(q=>!!q.marks===test)
 el('views').replaceChildren();el('pins').disabled=!test
 for(let v of a)btn('views',String(v.frame),()=>show(v))
 show(a[0])
}
el('pins').onchange=()=>show(current);el('which').onchange=list;list();blend()
for(let [j,a] of Object.entries(poses)){
 let t=pics.find(x=>x.frame==j),e=t?t.marks.map(x=>x[5]):[]
 let row=el('records').tBodies[0].insertRow()
 for(let s of [j,a.inliers,num(a.median_background_px),e.length,e.length?num(med(e)):'—',e.length?num(Math.max(...e)):'—'])row.insertCell().textContent=s
}
function bars(rad){
 let t=stats[rad].pooled,a=t.AbsRel_pct
 el('bars').replaceChildren()
 for(let [key,name,c] of [['idw_z','Только четыре опоры','#abc2d6'],['idw_mono','Опоры + DA3 по одному кадру','#ef9e64'],['idw_multi','Опоры + DA3 по шести видам','#65decf']]){
  let d=document.createElement('div');d.innerHTML='<span>'+name+'</span><b>'+num(a[key],3)+'%</b><i><em style="background:'+c+';width:'+a[key]*38+'%"></em></i>';el('bars').appendChild(d)
 }
 el('obs').textContent='Наблюдений — '+t.n+'. Радиус исключения — '+rad+' px.'
 document.querySelectorAll('#radii button').forEach(b=>b.classList.toggle('on',b.textContent===rad+' px'))
}
for(let r of Object.keys(stats))btn('radii',r+' px',()=>bars(r));bars('32')
function init(){THREE.ColorManagement.legacyMode=false;
 const target=el('orbit'),scene=new THREE.Scene(),camera=new THREE.OrthographicCamera(-1,1,1,-1,.01,40)
 const r=new THREE.WebGLRenderer({alpha:true,antialias:true,preserveDrawingBuffer:true})
 r.outputEncoding=THREE.sRGBEncoding
 r.setPixelRatio(Math.min(devicePixelRatio||1,2))
 let box=new THREE.Group();scene.add(box)
 for(let [name,[tris,cols]] of Object.entries(mesh)){
  let g=new THREE.BufferGeometry(),cc=[],pos=[]
  tris.forEach((t,i)=>{let c=new THREE.Color('#'+cols[i]);for(let v of t){pos.push(v[0],v[2]+.409,-v[1]);cc.push(c.r,c.g,c.b)}})
  g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3))
  g.setAttribute('color',new THREE.Float32BufferAttribute(cc,3))
  g.computeVertexNormals()
  let obj=new THREE.Mesh(g,new THREE.MeshStandardMaterial({vertexColors:true,side:THREE.DoubleSide,roughness:.94}))
  obj.name=name;box.add(obj)
 }
 let key=new THREE.DirectionalLight(0xfff6e7,.54);key.position.set(3,6,4);scene.add(key)
 let fill=new THREE.DirectionalLight(0xe2edff,.23);fill.position.set(-4,3,-2);scene.add(fill)
 scene.add(new THREE.HemisphereLight(0xfffefa,0xe4ddd1,.61))
 let alpha=-.62,beta=.36,scale=1
 function draw(){
  let w=target.clientWidth,h=target.clientHeight,l=.83/scale
  camera.top=l;camera.bottom=-l;camera.left=-l*w/h;camera.right=l*w/h
  camera.position.set(4*Math.sin(alpha)*Math.cos(beta),4*Math.sin(beta),4*Math.cos(alpha)*Math.cos(beta))
  camera.lookAt(0,0,0);camera.updateProjectionMatrix();r.render(scene,camera)
 }
 function resize(){r.setSize(target.clientWidth,target.clientHeight,false);draw()}
 resize();new ResizeObserver(resize).observe(target);target.insertBefore(r.domElement,el('orbitBadge'));target.querySelector('img').hidden=true;target.querySelector('img').style.display='none'
 function angle(a,b=.12,s=1.22){alpha=a;beta=b;scale=s;draw()}
 el('front').onclick=()=>angle(0);el('back').onclick=()=>angle(Math.PI);el('side').onclick=()=>angle(1.57)
 el('reset').onclick=()=>{el('top').checked=true;el('top').onchange();angle(-.62,.36,1)}
 el('top').onchange=()=>{box.children.forEach(o=>{if(['roof','stacks','fascia','seams','dormer'].includes(o.name))o.visible=el('top').checked});draw()}
 let start=null
 target.onpointerdown=e=>{target.setPointerCapture(e.pointerId);start=[e.clientX,e.clientY,alpha,beta]}
 target.onpointermove=e=>{if(start){alpha=start[2]-(e.clientX-start[0])*.01;beta=Math.min(1.56,Math.max(-.18,start[3]+(e.clientY-start[1])*.008));draw()}}
 target.onpointercancel=target.onpointerup=()=>start=null
 target.addEventListener('wheel',e=>{e.preventDefault();scale=Math.min(3,Math.max(.65,scale*Math.exp(-e.deltaY*.001)));draw()},{passive:false})
}
try{init()}catch(e){el('orbitBadge').textContent='Статичный вид';el('draghelp').textContent='Для вращения модели нужен WebGL. Сравнение снимков доступно без него.';for(let id of ['front','back','side','top','reset'])el(id).disabled=true}
