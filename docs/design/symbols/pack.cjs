// Produce a standalone local HTML study. Assets, scripts and license notices stay inline.
const fs = require('node:fs')
const path = require('node:path')
const read = (name,encoding='utf8') => fs.readFileSync(path.join(__dirname,name),encoding)
const output = process.argv[2]
if (!output) throw new Error('Pass the output HTML path as the first argument.')
const image = read('../rooftop.png','base64')
const style = read('style.css').replace('url(../rooftop.png)',()=> 'url("data:image/png;base64,'+image+'")')
const scripts = []
const page = read('index.html')
  .replace('<link rel="stylesheet" href="style.css">', () =>
    '<style>'+style+'</style>')
  .replace(/<script defer src="([^"]+)"><\/script>/g, (_,name) => {
    scripts.push('<script>\n'+read(name).replaceAll('</script>', '<\\/script>')+'\n</script>')
    return ''
  })
  .replace('</body>',()=>scripts.join('\n')+'\n</body>')
if (scripts.length !== 4 || !page.includes('data:image/png')) throw new Error('Check the HTML and stylesheet asset references.')
fs.writeFileSync(output,page)
console.log('Wrote',output)
