"""Derive an AI-readable manuscript and editable SVG files from the print source."""
from pathlib import Path
import re
from lxml import html

ROOT = Path(__file__).resolve().parents[1] / 'report'
source = (ROOT / 'index.html').read_text(encoding='utf8')
doc = html.fromstring(source)
charts = iter(re.findall(r'<svg\b.*?</svg>', source, re.S))
(ROOT / 'charts').mkdir(exist_ok=True)
out = []


def inline(el):
    s = el.text or ''
    for item in el:
        t = inline(item)
        if item.tag == 'a':
            href = item.get('href')
            t = f'[{t.strip("[]")}]({href})'
        elif item.tag == 'br':
            t = ' '
        elif item.tag == 'sup':
            t = ' ' + t
        s += t + (" " if item.get("class") == "no" else "") + (item.tail or '')
    return ' '.join(s.split())


def render(el):
    global count
    tag = el.tag
    kind = el.get('class', '').split()
    if tag in ('h1', 'h2', 'h3'):
        prefix = f'## {page:02d} ' if tag == 'h1' else '#' * (int(tag[1]) + 1) + ' '
        out.append(prefix + inline(el))
    elif tag == 'table':
        rows = []
        for row in el.xpath('.//tr'):
            cells = [inline(c).replace('|', r'\|') for c in row]
            rows.append('| ' + ' | '.join(cells) + ' |')
            if len(rows) == 1:
                rows.append('|' + '---|' * len(cells))
        out.append('\n'.join(rows))
    elif tag == 'figure':
        count += 1
        label = inline(el.find('figcaption')) if el.find('figcaption') is not None else ''
        img = el.find('img')
        if img is not None:
            path = img.get('src')
        else:
            assert el.find('svg') is not None
            path = f'charts/page-{page:02d}-{count}.svg'
            raw = next(charts)
            svg = raw.replace('width="100%"', 'width="840" font-family="Noto Sans KR, Malgun Gothic, sans-serif"', 1)
            (ROOT / path).write_text(svg.replace('><', '>\n<') + '\n', encoding='utf8', newline='\n')
        out.append(f'![{label or "그림"}]({path})' + ('\n\n' + label if label else ''))
    elif 'reference' in kind:
        a,b = el.xpath('.//p')
        out.append(f'<a id="{el.get("id")}"></a>\n\n**{el[0].text}**  {inline(a)}\n\n{inline(b)}')
    elif 'kpis' in kind:
        out.append('\n'.join('- ' + ' '.join(inline(c) for c in item) for item in el))
    elif tag == 'blockquote' or 'note' in kind:
        out.append('> ' + inline(el))
    elif tag == 'p' or not len(el):
        out.append(inline(el))
    else:
        assert not (el.text or '').strip(), el.tag
        for sub in el:
            render(sub)


for page, section in enumerate(doc.xpath('//section'), 1):
    count = 0
    if page == 1:
        out.extend(['# ' + inline(section.find('h1')), inline(section[2]),
                    f'![{section[3][0].get("alt")}]({section[3][0].get("src")})',
                    ' '.join(map(inline, section[4])), ' '.join(el.strip() for el in section[5].itertext() if el.strip())])
    else:
        render(section.find('main'))
assert next(charts, None) is None
text = '\n\n'.join(s for s in out if s) + '\n'
(ROOT / 'manuscript.ko.md').write_text(text, encoding='utf8', newline='\n')
print('pages', page, 'tables', len(doc.xpath('//table')), 'charts', len(doc.xpath('//svg')))
