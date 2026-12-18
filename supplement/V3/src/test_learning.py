from test_portal import *
import csv
def run(browser):
    with browser.new_context(locale='ko-KR',viewport={'width':1440,'height':975},service_workers='block',accept_downloads=True) as ctx:
        errors=[]
        page=ctx.new_page()
        page.set_default_timeout(9000)
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:errors.append(r.url) if not r.url.startswith(('data:','blob:','file:')) else None)
        page.goto((B/'Training'/'index.html').as_uri())
        page.evaluate("document.fonts.ready")
        assert not errors,errors
        page.wait_for_selector('#line path',state='attached')
        page.screenshot(path=tmp/'Learn_all.jpg',quality=90,full_page=True)
        r=page.evaluate("""()=>runs.map((r,i)=>{
          buttons[i].click();if(R!==r)throw Error(r.name);
          for (let m of ['1','2','3','5']){
            let t=Q('metric');t.value=m;t.onchange();
            if(/undefined|NaN|Infinity/.test(Q('line').innerHTML))throw Error('chart');
          }
          Q('metric').value='1';Q('metric').onchange();
          for(let j=0;j<r.keys.length;j++){
            Q('scrub').value=j;Q('scrub').oninput({target:Q('scrub')});
            if(!Q('code').innerText&&!Q('code').textContent)throw Error('hidden');
            if(!Q('code').textContent.includes(r.keys[j].checkpoint))throw Error('hash');
            if(K!==j)throw Error('selection');
          }
          if(!Q('pick').disabled){Q('pick').click();if(!R.keys[K].selected)throw Error('pick')}
          return [r.name,r.keys.length,r.data.length]
        })""")
        print('COVERAGE',len(r),sum(x[1] for x in r),sum(x[2] for x in r),flush=True)
        assert len(r)==14
        page.locator('[data-id="11"]').click()
        page.locator('#pick').click()
        assert '880' in page.locator('#nums').inner_text()
        with page.expect_download() as info:page.locator('#csv').click()
        data=list(csv.reader(info.value.path().open()))
        assert len(data)==3602 and data[1][2]=='0' and data[-1][2]=='3600'
        page.locator('#line').click(position={'x':130,'y':105})
        page.locator('#hashes summary').click()
        for w,h in ((1280,880),(1030,790),(390,870),(348,810)):
            page.set_viewport_size({'width':w,'height':h});page.wait_for_timeout(250)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),w
            page.screenshot(path=tmp/f'Learn_{w}.jpg',quality=87,full_page=True)
        assert not errors,errors
        (tmp/'learn_qa.json').write_text(json.dumps(dict(errors=errors,navigation=r,metric_count=4,csv_rows=len(data),data=hashlib.sha256((B/'Training/data.js').read_bytes()).hexdigest()),indent=2))
        print('TRAINING_QA_OK',len(data),flush=True)
if __name__=='__main__':
    with sync_playwright() as p:
        b=launch(p)
        try:run(b)
        finally:b.close()
