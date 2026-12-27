"""Render the three matching building pages and their landing cards."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

examples={
'barn':('barn','Barn','32 рабочих фото и 3 отложенных. Эталон — лазерный скан.','Для обхода Barn сопоставлялись до шести соседних кадров в каждом направлении по кольцу. Ограничение исключает ложные связи между похожими решётками противоположных фронтонов.','В скане Barn оценили землю по моде нижней трети высот. Выше 0,5 м выбрали крупнейшую связную область ячеек 10 × 10 см с восемью или более отражениями. Её габарит зависит от фильтрации и выступов. Для оценки поверхностей оставили крупнейшую связную компоненту в 3D с шагом 20 см.','Фотографии и скан © Knapitsch et al., 2017. <a href="https://www.tanksandtemples.org/download/">Tanks and Temples</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Изображения уменьшены, добавлены контуры и проекции.'),
'rein':('rein','Дом в Южном Тироле','Rein in Taufers. 63 рабочих фото и 13 отложенных. Без 3D-эталона.','Для серии из Тироля использованы по пять соседних кадров с каждой стороны и дополнительные пары каждого шестого кадра. На двух отложенных фотографиях дом виден недостаточно для разметки.','','Фотографии © Shahriar Shahrabi, Rein in Taufers, 2020. <a href="https://github.com/IRCSS/Tyrol-Church-Photogrammetry-Dataset">Исходная серия</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Изображения уменьшены, добавлены контуры и проекции.'),
'gold':('gold-coast','Gold Coast · Building 1','31 рабочее фото и 6 отложенных. Эталон — CityGML.','Для нерегулярного облёта Gold Coast использованы все пары рабочих снимков. Набор из 37 ракурсов был отобран в предыдущем проекте с использованием данных съёмки. Положение каждой камеры заново вычислено по пикселям.','У Gold Coast габарит вычислен по вершинам корпуса Building 1 в CityGML. Из выборки для сравнения поверхности исключены грани с классом GroundSurface.','Съёмка и модель CityGML — <a href="https://github.com/gdslab/GT-LOD3-Benchmark">GT-LOD3 Benchmark</a>, <a href="https://stac.d2s.org/collections/ee10a5c0-2554-44e5-b59f-81eedfe02eb6?language=en">Gold Coast, Building 1</a>. Снимки уменьшены и размечены.')}

def cards():
    result = ['<h2 id="buildings">Реконструкция зданий по фото без готовых поз камер</h2>']
    for key, (slug, title, desc, *_) in examples.items():
        result.append(f"""<a id="{key}" class="barn-demo" href="{slug}/">
  <img src="{slug}/pair/cover.webp" alt="Модель здания · {title}">
  <span><strong>{title}</strong><small>{desc}</small>
  <small>Два агента по одним снимкам. Сравните модели с DA3-Small и без неё.</small></span>
  <b>Сравнить в 3D →</b>
</a>""")
    return "\n".join(result)


def render():
    template = Path(__file__).with_name('building.html').read_text(encoding='utf-8')
    for key, (slug, title, desc, rule, gt, source) in examples.items():
        page = template
        values = dict(TITLE=title, KEY=key, SUMMARY=desc, PAIRS=rule, GT=gt, CREDIT=source)
        for name, value in values.items():
            page = page.replace('__' + name + '__', value)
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
