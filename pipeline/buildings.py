"""Render the three matching building pages and their landing cards."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

examples={
'barn':('barn','Barn','32 рабочих фото и 3 отложенных. Эталон — лазерный скан.','Для обхода Barn сопоставлялись до шести соседних кадров в каждом направлении по кольцу. Ограничение снижает риск ложных связей между похожими решётками противоположных фронтонов.','Для определения масштаба Barn из лазерного скана выделили здание выше 50 см от земли. Для показа и расчёта F1 включили также измеренные точки у основания. На высоте 10–50 см оставили точки в пределах 20 см в плане от стен, ниже — в пределах 4 см от нижнего ряда. Так отсекается большая часть дорожки. Скан прорежен до одной точки на куб со стороной 4 см. У земли возможны пропуски и отдельные точки покрытия.','Фотографии и скан © Knapitsch et al., 2017. <a href="https://www.tanksandtemples.org/download/">Tanks and Temples</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Изображения уменьшены, добавлены контуры и проекции.'),
'rein':('rein','Дом в Южном Тироле','Rein in Taufers. 63 рабочих фото и 13 отложенных. Без 3D-эталона.','Для серии из Тироля использованы по пять соседних кадров с каждой стороны и дополнительные пары каждого шестого кадра. На двух отложенных фотографиях дом виден недостаточно для разметки.','','Фотографии © Shahriar Shahrabi, Rein in Taufers, 2020. <a href="https://github.com/IRCSS/Tyrol-Church-Photogrammetry-Dataset">Исходная серия</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Изображения уменьшены, добавлены контуры и проекции.'),
'gold':('gold-coast','Gold Coast · Building 1','31 рабочее фото и 6 отложенных. Эталон — CityGML.','Для нерегулярного облёта Gold Coast использованы все пары рабочих снимков. Набор из 37 ракурсов был отобран в предыдущем проекте с использованием данных съёмки. Положение каждой камеры заново вычислено по пикселям.','CityGML Gold Coast — вручную построенная модель. Для проёмов авторы использовали аэроснимки этой же съёмки. Независимого лазерного измерения в этой проверке нет. Габарит вычислен по вершинам Building 1 в CityGML. Стены показаны и проверены по всей высоте. Поверхности грунта с классом GroundSurface исключены.','Съёмка и модель CityGML — <a href="https://github.com/gdslab/GT-LOD3-Benchmark">GT-LOD3 Benchmark</a>, <a href="https://stac.d2s.org/collections/ee10a5c0-2554-44e5-b59f-81eedfe02eb6?language=en">Gold Coast, Building 1</a>. Снимки уменьшены и размечены.')}

def _metric_cells(a, b, precision=1):
    def cell(value):
        text = f"{100 * value:.{precision}f}%".replace(".", ",")
        return f"<td>{text}</td>"

    return cell(a) + cell(b)


def results():
    primary, secondary, effects = [], [], []
    names={'barn':'Barn','rein':'Южный Тироль','gold':'Gold Coast'}
    positive=0
    for key,(slug,*_) in examples.items():
        folder=ROOT/slug/'pair'
        data=json.loads((folder/'data.json').read_text(encoding='utf-8'))
        assert data['protocol']=='independent-prospective-01'
        a,b=[data['methods'][k] for k in ('plain','depth')]
        z=json.loads((folder/'control.json').read_text(encoding='utf-8'))['method']
        assert data['direct']['control_sealed_before_scoring']
        v=data['direct']['iou']['median_pp']
        positive+=int(v>0)
        txt=f"{v:+.3f}".replace('.',',').replace('-','−')
        effects.append(f'<li><a href="{slug}/?pair=weights&amp;rev=p01">{names[key]}</a><strong>{txt} п. п.</strong></li>')
        for left,kind,rows in [(z,'weights',primary),(a,'agents',secondary)]:
            iou=_metric_cells(left['iou'],b['iou'],2)
            f1=_metric_cells(left['gt']['f1_10cm'],b['gt']['f1_10cm']) if data['metric'] else '<td class="no-reference" colspan="2">Нет эталона</td>'
            rows.append(f'      <tr><th scope="row"><a href="{slug}/?pair={kind}&amp;rev=p01">{names[key]}</a></th>{iou}{f1}</tr>')

    def table(rows,left,right,label):
        body="\n".join(rows)
        return f"""<table aria-label="{label}" aria-describedby="building-metrics">
      <colgroup span="1"></colgroup><colgroup span="2"></colgroup><colgroup span="2"></colgroup>
      <thead>
        <tr><th rowspan="2" scope="col">Здание</th><th colspan="2" scope="colgroup">IoU силуэта</th><th colspan="2" scope="colgroup">F1 при 10 см</th></tr>
        <tr><th scope="col">{left}</th><th scope="col">{right}</th><th scope="col">{left}</th><th scope="col">{right}</th></tr>
      </thead>
      <tbody>
{body}
      </tbody>
    </table>"""

    headline=['Ни у одного из трёх зданий медиана парных изменений IoU не была положительной','Устойчивого улучшения силуэта от поправок DA3 нет','Медиана парных изменений IoU положительна у двух из трёх зданий','На всех трёх зданиях парное изменение IoU положительно по медиане'][positive]
    return f"""<div class="building-results" lang="ru">
  <div class="finding">
    <h3>{headline}</h3>
    <p>Для каждого здания агент с DA3 подготовил две версии модели. При тех же камерах и разметке вес измерений DA3-Small менялся от 0% до 25%. Ниже приведена медиана разностей IoU по снимкам.</p>
    <ul class="effects">{''.join(effects)}</ul>
    <p>В Тироле IoU вырос на 9 из 11 снимков, но расширение маски на 2 пикселя меняет знак медианы. В Barn знак зависит от одного снимка. Проверены только численные поправки. Агент видел глубину при выборе формы обеих версий.</p>
  </div>
  <div>
    <h3>Один агент · контроль веса глубины</h3>
    {table(primary,'Вес 0%','Вес 25%','Один агент, две версии')}
    <p id="building-metrics">IoU — медиана на 3, 11 и 6 размеченных отложенных фото. Разность двух медиан может отличаться от медианы разностей. F1 оценивает внешнюю форму после задания одного размера и совмещения по эталону.</p>
    <details class="agent-scores"><summary>Два независимых агента на каждое здание</summary>
      {table(secondary,'Без DA3','С DA3','Два агента')}
      <p>У каждого агента свои камеры из COLMAP и свои решения о деталях. В каждой ветке по одному запуску. В Gold Coast разница F1 между агентами сокращается с 9,25 до 0,94 п. п. при двух исходных положениях ICP. Итог зависит от совмещения с эталоном.</p>
    </details>
  </div>
</div>
<p class="building-tools">P01 · 6 независимых запусков, 9 сеток. Данные и правила оценки зафиксированы заранее. Здания уже исследовались ранее. <a href="https://github.com/yu432/visualizer_phd/blob/86f800dab093e7493d1aa44657df6f15ce2bfd8d/pipeline/p01/PROTOCOL.md">Протокол</a> · <a href="https://github.com/yu432/visualizer_phd/blob/main/pipeline/p01/README.md">Аудит и ограничения</a> · <a href="pipeline/p01/Paired-controls.csv">Результаты CSV</a></p>"""


def cards():
    result = ['<h2 id="buildings">Реконструкция зданий по фото без готовых поз камер</h2>', results()]
    for key, (slug, title, desc, *_) in examples.items():
        result.append(f"""<a id="{key}" class="barn-demo" href="{slug}/?rev=p01">
  <img src="{slug}/pair/cover.webp?v=p01" alt="Модель здания · {title}">
  <span><strong>{title}</strong><small>{desc}</small></span>
  <b>Сравнить в 3D →</b>
</a>""")
    return "\n".join(result)


def gt_controls(view):
    return f"""<div class="gt-controls" data-gt="{view}">
  <label title="Показать эталон бирюзовым поверх модели"><input id="{view}-gt" type="checkbox" autocomplete="off">Наложить GT</label>
  <input id="{view}-opacity" type="range" min="0" max="100" value="55" autocomplete="off" aria-label="Непрозрачность GT" title="Непрозрачность GT">
  <output for="{view}-opacity" aria-live="off">55%</output>
</div>
"""


def render():
    template = Path(__file__).with_name('building.html').read_text(encoding='utf-8')
    for key, (slug, title, desc, rule, gt, source) in examples.items():
        page = template
        parameters = json.loads(Path(__file__).with_name('p01').joinpath('parameters.json').read_text(encoding='utf-8'))[key]
        values = dict(PARAMETERS=parameters, TITLE=title, KEY=key, SUMMARY=desc, PAIRS=rule, GT=gt, CREDIT=source)
        for name, value in values.items():
            page = page.replace('__' + name + '__', value)
        for view in ('orbit', 'photo'):
            controls = gt_controls(view) if gt else ''
            page = page.replace('__GT_' + view.upper() + '__', controls)
        if not gt:
            page = re.sub('<details class="hasgt">.*?</details>', '', page, flags=re.S)
            page = re.sub('<button [^>]*class="hasgt"[^>]*>Эталон</button>', '', page)
        assert not re.search(r'__[A-Z]+__', page)
        (ROOT / slug / 'index.html').write_text(page, encoding='utf-8')

    home = ROOT / 'index.html'
    html = home.read_text(encoding='utf-8')
    start = html.index('<h2 id="buildings">')
    end = html.index('<h2 id="scenes">', start)
    home.write_text(html[:start] + cards() + '\n\n' + html[end:], encoding='utf-8')


if __name__ == '__main__':
    render()
