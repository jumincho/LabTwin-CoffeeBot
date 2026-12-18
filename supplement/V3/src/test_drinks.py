"""Exercise all local cup views including offline hashes, resizing and navigation."""
from playwright.sync_api import sync_playwright
from pathlib import Path
import numpy as np,json,sys,io
from PIL import Image
B=Path(__file__).resolve().parents[1];dest=B/'tmp';tag=sys.argv[1]
def run(t):
    errors=[];tasks=[]
    def fail(x):errors.append(x);print('ERROR',x,flush=True)
    t.on('pageerror',lambda e:fail(str(e)[:180]))
    t.on('request',lambda r:fail(r.url) if not r.url.startswith(('file:','data:','blob:')) else None)
    t.on('console',lambda c:fail(c.text[:180]) if c.type=='error' else None)
    def snap(name):
        png=t.screenshot(path=str(dest/f'{tag}{name}.png'),full_page=True)
        assert np.asarray(Image.open(io.BytesIO(png))).std()>20.
        assert t.evaluate('document.documentElement.scrollWidth<=innerWidth')
    def goto(k,i):
        t.select_option('#model',k)
        t.select_option('#take',str(i))
        t.wait_for_function("v=>document.querySelector('#views').dataset.ready==v&&document.querySelector('#busy').hidden",arg=k+str(i),timeout=40000)
        t.wait_for_timeout(235)
        stat=t.evaluate("()=>['clock','tilt','margin','n','lost0','lost2'].map(v=>document.getElementById(v).textContent)")
        assert all(stat) and not any('NaN' in x for x in stat)
        print(k,i,stat,flush=True);tasks.append([k,i,stat])
    t.goto((B/'Liquid'/'index.html').as_uri())
    m=t.evaluate('window.drinkMenu')
    assert t.locator('#views canvas').count()==2
    for k in m['phases']:
        for i in m['keys']:
            goto(k,i)
            if i==23:
                snap(k+'23')
                t.click('#orient');t.click('#play');t.wait_for_timeout(890);t.click('#play')
                assert t.locator('#clock').inner_text()!=tasks[-1][2][0]
                t.click('#next');t.click('#prev')
                t.evaluate("document.querySelector('#slider').value=265;document.querySelector('#slider').dispatchEvent(new Event('input'))")
                t.wait_for_timeout(240)
                snap(k+'23end');t.click('#reset')
            if i==14:
                t.mouse.move(251,310);t.mouse.down();t.mouse.move(333,324,steps=3);t.mouse.up()
                t.evaluate("document.querySelector('#slider').value=135;document.querySelector('#slider').dispatchEvent(new Event('input'))")
                t.wait_for_timeout(280);snap(k+'14');t.click('#reset')
    assert t.locator('#cells > *').count()==48
    t.set_viewport_size(dict(width=393,height=840));t.wait_for_timeout(440);snap('mobile')
    assert not errors,errors
    print('PASSED',len(tasks),flush=True)
    (dest/(tag+'.json')).write_text(json.dumps(dict(menu=m,tasks=tasks,errors=errors),ensure_ascii=False,indent=2))
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,args=['--enable-unsafe-swiftshader','--disable-background-networking','--no-first-run','--no-default-browser-check','--disable-dev-shm-usage'])
    try:run(browser.new_page(viewport=dict(width=1440,height=950)))
    finally:browser.close()
