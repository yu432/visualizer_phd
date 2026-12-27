// Z-up, metres in a local frame. One length anchors the scale.
function makeViewer(){
  const T=THREE, canvas=document.querySelector('canvas'), stage=canvas.parentNode;
  const el=id=>document.getElementById(id);
  const renderer=new T.WebGLRenderer({canvas,alpha:true,antialias:true});
  renderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1));
  const scene=new T.Scene(), camera=new T.OrthographicCamera(-1,1,1,-1,.1,200);
  camera.up.set(0,0,1);
  const grid=new T.GridHelper(40,40,0x5e7593,0x4c647c);
  grid.rotation.x=Math.PI/2;grid.position.z=-.03;
  grid.material.transparent=true;grid.material.opacity=.24;
  scene.add(grid);
  let yaw, pitch, magnification, center, current, version=0, width,height;
  const cache=new Map();
  function render(){
    const r=44*Math.cos(pitch);
    camera.position.set(r*Math.sin(yaw),-r*Math.cos(yaw),44*Math.sin(pitch)).add(center);
    camera.lookAt(center);
    const span=Math.max(23.5,15.5*width/height)/magnification;
    camera.left=-span/2;camera.right=span/2;
    camera.top=span*height/width/2;camera.bottom=-camera.top;
    camera.updateProjectionMatrix();
    if(current?.isPoints)current.material.size=Math.min(8,Math.max(1.6,1.95*width/span/32));
    renderer.render(scene,camera);
  }
  function size(){
    width=stage.clientWidth;height=stage.clientHeight;
    renderer.setSize(width,height,false);render();
  }
  function pose(key){
    yaw=key==='entrance'?-1.51:key==='plan'?0:-.59;
    pitch=key==='entrance'?.09:key==='plan'?Math.PI/2-.0001:.42;
    magnification=key==='entrance'?1.55:1;
    center=new T.Vector3(key ? 0 : .65,0,key==='entrance'?2:2.12);
    for(const k of ['plan','entrance'])el(k).setAttribute('aria-pressed',k===key);
  }
  pose();size();new ResizeObserver(size).observe(stage);
  for(const k of ['reset','plan','entrance'])el(k).onclick=()=>{
    pose(el(k).getAttribute('aria-pressed')==='true'?'reset':k);render();
  };
  function zoom(factor){magnification=Math.min(6,Math.max(.55,magnification*factor));render()}
  el('plus').onclick=()=>zoom(1.22);el('minus').onclick=()=>zoom(1/1.22);
  function orbit(dx,dy){
    yaw-=dx*.009; pitch=Math.max(-.32,Math.min(Math.PI/2-.0001,pitch+dy*.009));
    for(const k of ['plan','entrance'])el(k).setAttribute('aria-pressed',false);
    render();
  }
  function pan(dx,dy){
    const u=(camera.right-camera.left)/width;
    center.addScaledVector(new T.Vector3().setFromMatrixColumn(camera.matrixWorld,0),-dx*u);
    center.addScaledVector(new T.Vector3().setFromMatrixColumn(camera.matrixWorld,1),dy*u);render();
  }
  const pointers=new Map();
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);pointers.set(e.pointerId,e)};
  canvas.onlostpointercapture=canvas.onpointerup=canvas.onpointercancel=e=>pointers.delete(e.pointerId);
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointermove=e=>{
    const prev=pointers.get(e.pointerId);if(!prev)return;
    const dx=e.clientX-prev.clientX,dy=e.clientY-prev.clientY;
    pointers.set(e.pointerId,e);
    if(pointers.size===2){
      const q=[...pointers.values()].find(p=>p.pointerId!==e.pointerId);
      const distance=p=>Math.max(1,Math.hypot(p.clientX-q.clientX,p.clientY-q.clientY));
      zoom(distance(e)/distance(prev));pan(dx/2,dy/2);
    }else if(e.buttons===2||e.shiftKey)pan(dx,dy);else orbit(dx,dy);
  };
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0015))},{passive:false});
  canvas.onkeydown=e=>{
    const moves={ArrowUp:[0,10],ArrowDown:[0,-10],ArrowLeft:[10,0],ArrowRight:[-10,0]};
    if(moves[e.key])orbit(...moves[e.key]);
    else if(['+','='].includes(e.key))zoom(1.2);
    else if(e.key==='-')zoom(1/1.2);
    else if(e.key==='Home')el('reset').click();else return;
    e.preventDefault();
  };
  function solid(data,scale){
    const palette={roof:0x60819f,wall:0xf2e6cf,screen:0xba9269,panel:0xd5c4a8,door:0xbb6e41,
      reveal:0xa79b87,passage:0x314151,base:0x727a83,lattice:0xa99c87,louver:0x285261,window:0x79e7ff,soffit:0x998979};
    const coords=[],colors=[],sun=new T.Vector3(-.1,-.62,.77).normalize();
    data.triangles.forEach((tri,i)=>{
      const p=tri.map(j=>new T.Vector3(...data.vertices[j]).add(new T.Vector3(0,0,.402)).multiplyScalar(scale));
      const n=new T.Triangle(...p).getNormal(new T.Vector3());
      const s=data.sem[data.labels[i]],color=new T.Color(palette[s.materialName]);
      const value=(.82+.22*n.dot(sun)+.08*n.z)*(s.detail==='porch'?.76:1);
      color.multiplyScalar(value);
      for(const v of p){coords.push(...v.toArray());colors.push(...color.toArray())}
    });
    const geo=new T.BufferGeometry();
    geo.setAttribute('position',new T.Float32BufferAttribute(coords,3));
    geo.setAttribute('color',new T.Float32BufferAttribute(colors,3));
    const mesh=new T.Mesh(geo,new T.MeshBasicMaterial({vertexColors:true,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}));
    mesh.add(new T.LineSegments(new T.EdgesGeometry(geo,2),new T.LineBasicMaterial({color:0x233745,transparent:true,opacity:.65})));
    return mesh;
  }
  async function load(key, scale){
    if(!['detailed','envelope','da3'].includes(key))throw Error('unknown layer');
    const res=await fetch(key==='da3' ? 'box/da3.bin' : key+'.json');
    if(!res.ok)throw Error(res.status);
    if(key!=='da3')return solid(await res.json(),scale);
    const bytes=new Int16Array(await res.arrayBuffer()),n=bytes.length/4;
    const pos=new Float32Array(n*3),colors=new Float32Array(n*3);
    for(let i=0;i<n;i++){
      let z=bytes[4*i+2]/1000;
      const shade=.54+.46*Math.max(0,Math.min(1,z/5.64));
      for(let j=0;j<3;j++){
        pos[3*i+j]=bytes[4*i+j]/1000;
        colors[3*i+j]=[.44,.88,.98][j]*shade;
      }
    }
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.BufferAttribute(pos,3));
    g.setAttribute('color',new T.BufferAttribute(colors,3));
    return new T.Points(g,new T.PointsMaterial({vertexColors:true,sizeAttenuation:false}));
  }
  return {async show(key,cm,scale){
    const ticket=++version, status=el('status');
    status.textContent='Загрузка…';status.hidden=cache.has(key);
    try{
      if(!cache.has(key))cache.set(key,load(key,scale));
      const obj=await cache.get(key);if(version!==ticket)return;
      if(current)scene.remove(current);
      current=obj;obj.recolor?.(cm);scene.add(obj);
      el('poster').hidden=true;status.hidden=true;render();
    }catch(e){
      cache.delete(key);if(version!==ticket)return;
      if(current)scene.remove(current);render();
      status.hidden=false;status.textContent='Ошибка загрузки. Выберите слой повторно.';console.error(e);
    }
  }};
}
