(async()=>{
  const title=document.querySelector('#current'),legend=document.querySelector('#legend');
  const buttons=[...document.querySelectorAll('[data-mode]')];
  const names={detailed:'Полная модель LoD3',envelope:'Стены и крыша',da3:'DA3-Small + COLMAP'};
  const result=await fetch('box/metrics.json');
  if(!result.ok)throw Error(result.status);
  const info=await result.json(),app=makeViewer();
  function show(key){
    for(const b of buttons)b.setAttribute('aria-pressed',b.dataset.mode===key);
    document.getElementById('manual').hidden=key==='da3';
    document.getElementById('automatic').hidden=key!=='da3';
    title.textContent=names[key];
    legend.textContent=key==='da3'?'150 000 точек · фильтрация по видам':'Шаг сетки — 1 м';
    app.show(key,0,info.scale_m_per_unit);
  }
  for(const b of buttons)b.onclick=()=>show(b.dataset.mode);
  show(new URLSearchParams(location.search).get('view')==='manual'?'detailed':'da3');
})().catch(err=>{document.querySelector('#status').textContent='3D недоступно. Модель можно скачать ниже.';console.error(err)});
