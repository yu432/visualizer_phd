"""Render the three matching building pages and their landing cards."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

examples={
'barn':('barn','Barn','32 рабочих фото и 3 отложенных. Эталон — лазерный скан.','Для обхода Barn сопоставлялись до шести соседних кадров в каждом направлении по кольцу. Ограничение исключает ложные связи между похожими решётками противоположных фронтонов.','Для определения масштаба Barn из лазерного скана выделили здание выше 50 см от земли. Для показа и расчёта F1 включили также измеренные точки у основания. На высоте 10–50 см оставили точки в пределах 20 см в плане от стен, ниже — в пределах 4 см от нижнего ряда. Так отсекается большая часть дорожки. Скан прорежен до одной точки на куб со стороной 4 см. У земли возможны пропуски и отдельные точки покрытия.','Фотографии и скан © Knapitsch et al., 2017. <a href="https://www.tanksandtemples.org/download/">Tanks and Temples</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Изображения уменьшены, добавлены контуры и проекции.'),
'rein':('rein','Дом в Южном Тироле','Rein in Taufers. 63 рабочих фото и 13 отложенных. Без 3D-эталона.','Для серии из Тироля использованы по пять соседних кадров с каждой стороны и дополнительные пары каждого шестого кадра. На двух отложенных фотографиях дом виден недостаточно для разметки.','','Фотографии © Shahriar Shahrabi, Rein in Taufers, 2020. <a href="https://github.com/IRCSS/Tyrol-Church-Photogrammetry-Dataset">Исходная серия</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Изображения уменьшены, добавлены контуры и проекции.'),
'gold':('gold-coast','Gold Coast · Building 1','31 рабочее фото и 6 отложенных. Эталон — CityGML.','Для нерегулярного облёта Gold Coast использованы все пары рабочих снимков. Набор из 37 ракурсов был отобран в предыдущем проекте с использованием данных съёмки. Положение каждой камеры заново вычислено по пикселям.','Для Gold Coast габарит вычислен по вершинам Building 1 в CityGML. Стены показаны и проверены по всей высоте. Поверхности грунта с классом GroundSurface исключены.','Съёмка и модель CityGML — <a href="https://github.com/gdslab/GT-LOD3-Benchmark">GT-LOD3 Benchmark</a>, <a href="https://stac.d2s.org/collections/ee10a5c0-2554-44e5-b59f-81eedfe02eb6?language=en">Gold Coast, Building 1</a>. Снимки уменьшены и размечены.')}

def _metric_cells(a, b):
    def cell(value, other):
        text = f"{100 * value:.1f}%".replace(".", ",")
        if value > other:
            text = f"<strong>{text}</strong>"
        return f"<td>{text}</td>"

    return cell(a, b) + cell(b, a)


def results():
    """Use the same frozen measurements as the individual viewers."""
    rows = []
    names = {'barn': 'Barn', 'rein': 'Южный Тироль', 'gold': 'Gold Coast'}
    for key, (slug, *_) in examples.items():
        data = json.loads((ROOT / slug / 'pair/data.json').read_text(encoding='utf-8'))
        a, b = (data['methods'][method] for method in ('plain', 'depth'))
        iou = _metric_cells(a['iou'], b['iou'])
        if data['metric']:
            f1 = _metric_cells(a['gt']['f1'], b['gt']['f1'])
        else:
            f1 = '<td class="no-reference" colspan="2">Нет эталона</td>'
        rows.append(f'      <tr><th scope="row"><a href="{slug}/">{names[key]}</a></th>{iou}{f1}</tr>')

    body = "\n".join(rows)
    return f"""<div class="building-results" lang="ru">
  <div class="finding">
    <h3>Устойчивого преимущества DA3 пока не видно</h3>
    <p>На Barn модель с DA3 точнее передала силуэт на фото, но хуже совпала с 3D-эталоном. На Gold Coast получилось наоборот.</p>
    <p>Для каждого здания два агента независимо построили модели по одним и тем же снимкам. Поэтому вклад DA3-Small пока нельзя отделить от решений агентов. Неизвестно, входили ли эти сцены в данные предобучения моделей.</p>
  </div>
  <div>
    <table aria-label="Результаты реконструкции с DA3 и без неё" aria-describedby="building-metrics">
      <colgroup span="1"></colgroup><colgroup span="2"></colgroup><colgroup span="2"></colgroup>
      <thead>
        <tr><th rowspan="2" scope="col">Здание</th><th colspan="2" scope="colgroup">IoU силуэта</th><th colspan="2" scope="colgroup">F1 поверхности</th></tr>
        <tr><th scope="col">Без DA3</th><th scope="col">С DA3</th><th scope="col">Без DA3</th><th scope="col">С DA3</th></tr>
      </thead>
      <tbody>
{body}
      </tbody>
    </table>
    <p id="building-metrics">IoU — медиана совпадения силуэтов на размеченных отложенных фото. F1 измеряет совпадение внешних поверхностей по всей высоте здания после совмещения с эталоном. Допуск равен 1% длины здания. Внутри каждой сцены с эталоном есть также F1 при 10 см.</p>
  </div>
</div>
<p class="building-tools">На каждой странице можно синхронно вращать модели, смотреть облака точек и накладывать модели на фото. Для Barn и Gold Coast включите «Наложить GT», чтобы сравнить обе модели с полупрозрачным эталоном.</p>"""


def cards():
    result = ['<h2 id="buildings">Реконструкция зданий по фото без готовых поз камер</h2>', results()]
    for key, (slug, title, desc, *_) in examples.items():
        result.append(f"""<a id="{key}" class="barn-demo" href="{slug}/">
  <img src="{slug}/pair/cover.webp" alt="Модель здания · {title}">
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
        values = dict(TITLE=title, KEY=key, SUMMARY=desc, PAIRS=rule, GT=gt, CREDIT=source)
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
