const $=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
let view=null, selected='detailed';
const labels={detailed:'Ручная модель по фото',reference:'Эталон CityGML'};
async function start(){
  try{view=makeViewer(); select('detailed');}
  catch(e){console.error(e);$('#status').textContent='Не удалось загрузить 3D. Обновите страницу.';}
}
function select(key){
  selected=key;
  all('[data-layer]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.layer===key));
  $('#current').textContent=labels[key];
  $('#legend').textContent=key==='reference'?'Исходная геометрия GT-LOD3':'37 фото и позы камер';
  if(view)view.show(key,0,1);
}
all('[data-layer]').forEach(b=>b.onclick=()=>select(b.dataset.layer));
start();
