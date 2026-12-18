"""Package and exercise the calibrated entry viewer on a file URL."""
from pathlib import Path
import json,hashlib,shutil,sys
from playwright.sync_api import sync_playwright
B=Path(__file__).resolve().parents[1];d=B/'Entry';d.mkdir(exist_ok=True)
info=json.loads((B/'records/analysis/entry_photometry.json').read_text())
for cam,x in info['images'].items():
    for k in [*x,'ref']:
        name='doorRaw'+str(int(cam[1:])) if k=='ref' else k+'_'+cam
        f=B/'tmp'/(name+'.png')
        assert hashlib.sha256(f.read_bytes()).hexdigest()==info['sha256'][name]
        shutil.copyfile(f,d/(cam+'_'+k+'.png'))
shutil.copyfile(B/'tmp/entry_refined_Detail.png',d/'detail.png')
(d/'index.html').write_text((B/'src/entry_view.html').read_text().replace('__DATA__',json.dumps(info,ensure_ascii=False)),encoding='utf8')
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,args=['--no-sandbox','--disable-dev-shm-usage','--disable-gpu','--allow-file-access-from-files'])
    page=b.new_page(viewport={'width':1420,'height':945})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((d/'index.html').as_uri())
    for index,(w,h) in enumerate([(1420,945),(385,832)]):
        page.set_viewport_size({'width':w,'height':h})
        page.locator('#quality').select_option('entry_refined')
        page.locator('[data-cam=C003]').click()
        page.locator('#half').click()
        page.locator('#mark').uncheck()
        page.evaluate('document.fonts.ready')
        page.evaluate('Promise.all([...document.images].map(x=>x.decode()))')
        page.screenshot(path=str(B/f'tmp/entryUI{index}.jpg'),quality=94,full_page=True)
        page.locator('#mark').check()
        assert page.locator('#marker').is_visible()
        assert page.locator('#marker rect').count()==8
        page.locator('#cg').click()
        assert page.locator('#seam').input_value()=='0'
        page.locator('#raw').click()
        assert page.locator('#seam').input_value()=='100'
        page.locator('#half').click()
        for cam,ent in info['images'].items():
            page.locator('[data-cam='+cam+']').click()
            for k,score in ent.items():
                page.locator('#quality').select_option(k)
                page.evaluate('Promise.all([...document.images].map(x=>x.decode()))')
                q=page.evaluate("()=>[document.querySelector('#model').naturalWidth,document.querySelector('#rgb').naturalHeight,document.body.scrollWidth]")
                assert page.locator('#mae').text_content()==f"{score['rgb_mae']:.2f}"
                assert q[0]==score['width'] and q[2]<=w+1,(q,w)
        print('PREVIEW',w,h,errors,flush=True)
    assert not errors
    b.close()
print('ENTRY_UI_OK',len(list(d.glob('*'))),sum(f.stat().st_size for f in d.iterdir()))
