// Export a single file for offline review. The PNG and both icon licenses travel with the UI.
const fs = require('node:fs')
const path = require('node:path')
const read = (name, encoding='utf8') => fs.readFileSync(path.join(__dirname,name),encoding)
const dest = process.argv[2]
if (!dest || path.resolve(dest) === path.join(__dirname,'workbench.html')) {
  throw new Error('Pass a separate destination HTML file')
}
const css = read('workbench.css').replace('url(rooftop.png)',()=> 'url("data:image/png;base64,'+read('rooftop.png','base64')+'")')
const page = read('workbench.html')
  .replace('<link rel="stylesheet" href="workbench.css">',()=>'<style>\n'+css+'\n</style>')
  .replace(/<script src="([^"]+)"><\/script>/g,(_,file)=>'<script>\n'+read(file).replaceAll('</script>', '<\\/script>')+'\n</script>')
if (page.includes('<script src') || !page.includes('data:image/png') || page.includes('href="workbench.css"')) {
  throw new Error('Unexpected asset references in export')
}
fs.writeFileSync(dest,page)
console.log('Wrote offline Worldcraft to',dest)
