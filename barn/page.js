const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const fmt = (v,d=1) => v.toFixed(d).replace('.',',');
const percent = v => fmt(v*100)+'%';
const groups = [
  ['Depth Anything 3 Small', {raw32:'Без коррекции',adj32:'Камеры и масштаб COLMAP',fuse32:'С проверкой по видам'}],
  ['Модель агента', {envelope:'Стены и крыша',porch:'+ входная ниша и проходы',openings:'+ двери, люки и панели',detailed:'+ экраны на фронтонах'}]
];
const titles = {raw32:'DA3-Small',adj32:'DA3-Small и COLMAP',fuse32:'DA3 после фильтрации',envelope:'Стены и крыша',porch:'Модель с входной нишей',openings:'Модель с проёмами',detailed:'Полная модель LoD3',reference:'Лазерный скан',distances:'Расстояние от LoD3 до скана'};
let metrics, cut='0.1', selected='detailed', mode='model', lastDA='fuse32', lastModel='detailed', view;
function writeStats(){
  const m=metrics[selected], [precision,recall]=m[cut];
  $('#stats').innerHTML=[['Медиана',fmt(m.median_pred_gt_cm,2)+' см'],['P90',fmt(m.p90_pred_gt_cm,1)+' см'],['Точность',percent(precision)],['Полнота',percent(recall)]].map(([label,v])=>'<div>'+label+'<strong>'+v+'</strong></div>').join('');
}
function update(){
  const cm=Math.round(Number(cut)*100), isScan=mode==='scan';
  const key=isScan?'reference':mode==='error'?'distances':selected;
  all('[data-mode]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.mode===mode));
  all('[data-cut]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.cut===cut));
  all('.row').forEach(b=>b.setAttribute('aria-pressed',b.dataset.key===selected));
  $('#current').textContent=titles[key];
  $('#legend').innerHTML=mode==='da'||mode==='error'?'<i></i> до '+cm+' см <i></i> свыше '+cm+' см':isScan?'208 961 точка · воксель 5 см':'Замкнутая оболочка · сетка 1 м';
  writeStats();
  if (isScan) $('#stats').innerHTML='<span>Скан служит эталоном. Выбранный метод для сравнения<br><strong>'+titles[selected]+'</strong></span>';
  if (view) view.show(key,cm,metrics.scale_m);
}
function choose(key){
  selected=key;
  if (key in groups[0][1]){lastDA=key;mode='da'}else{lastModel=key;mode='model'}
  update();
}
function chart(){
  $('tbody').replaceChildren();
  const cm=Math.round(Number(cut)*100);
  $('#fhead').textContent='F1 при '+cm+' см';
  all('.row').forEach(b=>{
    const k=b.dataset.key,m=metrics[k], [p,r,f]=m[cut];
    b.style.setProperty('--pct',100*f+'%');
    b.querySelector('span').textContent=percent(f);
    const tr=$('tbody').insertRow();
    [titles[k],fmt(m.median_pred_gt_cm,2),fmt(m.p90_pred_gt_cm,2),percent(p),percent(r),percent(f)].forEach(v=>tr.insertCell().textContent=v);
  });
  const base=metrics.envelope[cut][2],full=metrics.detailed[cut][2],da=metrics.fuse32[cut][2];
  $('#conclusion').innerHTML='При допуске '+cm+' см стены и крыша дают <strong>'+percent(base)+' F1</strong>. У детальной модели '+percent(full)+' ('+(full>base?'+':'−')+fmt(Math.abs(full-base)*100)+' п. п.), у DA3-Small после фильтрации '+percent(da)+'. Общая метрика слабо отражает качество отдельных проёмов.';
  update();
}
async function start(){
  const res=await fetch('metrics.json');
  if(!res.ok) throw Error(res.status);
  metrics=await res.json();
  for(const [title,methods] of groups){
    const group=document.createElement('div');
    group.className='group';group.innerHTML='<h3>'+title+'</h3>';
    for (const [key,label] of Object.entries(methods)){
      const b=document.createElement('button');b.className='row';b.dataset.key=key;
      b.innerHTML=label+'<span></span>';b.onclick=()=>choose(key);group.append(b);
    }
    $('#methods').append(group);
  }
  all('[data-mode]').forEach(b=>b.onclick=()=>{
    mode=b.dataset.mode;
    if(mode==='model')selected=lastModel;
    if(mode==='da')selected=lastDA;
    if(mode==='error')selected='detailed';
    update();
  });
  all('[data-cut]').forEach(b=>b.onclick=()=>{cut=b.dataset.cut;chart()});
  try{view=makeViewer()}catch(err){
    console.error(err);$('#status').textContent='3D недоступно. Откройте модель GLB.';
    all('#stage button').forEach(el=>el.hidden=true);
  }
  chart();
}
start().catch(err=>{console.error(err);$('#status').textContent='Не удалось загрузить данные. Обновите страницу.'});
