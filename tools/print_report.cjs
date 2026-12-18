// Run with Node and Playwright. All report resources are local.
const { chromium } = require('playwright')
const { pathToFileURL } = require('node:url')
const path = require('node:path')
const fs = require('node:fs')
const root = path.join(__dirname, '..')
const dest = path.join(root, 'build', 'edited.pdf')

async function main() {
  const options = {headless:true, args:['--disable-background-networking']}
  if (process.env.CHROME_CHANNEL) options.channel = process.env.CHROME_CHANNEL
  const browser = await chromium.launch(options)
  try {
    const page = await browser.newPage({offline:true, viewport:{width:1280, height:1200}})
    await page.emulateMedia({media:'print'})
    await page.goto(pathToFileURL(path.join(root, 'report', 'index.html')).href)
    const result = await page.evaluate(async () => {
      await document.fonts.ready
      await Promise.all([...document.images].map(img => img.decode()))
      const errors = []
      for (const f of document.fonts) if (f.status !== 'loaded') errors.push(f.family)
      for (const link of document.querySelectorAll('a[href^="#"]')) {
        if (!document.getElementById(link.hash.slice(1))) errors.push(link.hash)
      }
      const sections = [...document.querySelectorAll('section')]
      for (const sec of sections) {
        const box = sec.getBoundingClientRect()
        const footer = sec.querySelector('footer')
        if (footer && sec.querySelector('main').lastElementChild.getBoundingClientRect().bottom >
            footer.getBoundingClientRect().top) errors.push(sec.id + ' footer')
        for (const node of sec.querySelectorAll('*')) {
          const r = node.getBoundingClientRect()
          if (r.left < box.left-1 || r.right > box.right+1 ||
              r.top < box.top-1 || r.bottom > box.bottom+1) {
            errors.push(sec.id + ' ' + node.tagName)
          }
        }
      }
      return {pages:sections.length, images:document.images.length, errors}
    })
    console.log(result)
    if (result.errors.length) throw Error('Check page layout, image and citation links')
    fs.mkdirSync(path.dirname(dest), {recursive:true})
    await page.pdf({path:dest, format:'A4', printBackground:true, preferCSSPageSize:true,
                    tagged:true, outline:true})
  } finally {
    await browser.close()
  }
}
main().catch(error => {console.error(error); process.exitCode=1})
