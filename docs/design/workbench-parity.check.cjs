
// Playwright is a review-only dependency. Tests also work on an exported single HTML file.
const {chromium,webkit}=require('playwright')
const {pathToFileURL}=require('node:url')
const path=require('node:path')
const assert=require('node:assert/strict')
const src=pathToFileURL(path.resolve(process.env.STUDY||path.join(__dirname,'workbench.html'))).href
const engine=process.env.WEBKIT?'WebKit':'Chromium'
const sizes=[[1440,860],[1280,720],[1100,700],[1024,768],[960,600],[800,600],[720,540],[390,844],[320,568]]
const locales=['en','es','ja','ar']

// Measure the same controls in both presentations. Vertically scrollable inspector content and the
// horizontal drawer strip are intentional. No other horizontal overflow should be necessary.
function layoutCases([width,height]){
  const report=[]
  const ids=['file','options','view','rail','tree','ins','tray','shelf']
  const graphActions=()=>Array.from(document.querySelectorAll('button[data-action]')).filter(el=>el.getClientRects().length).map(el=>el.dataset.action)
  const visible=el=>el.getClientRects().length>0
  for(const language of ['en','es','ja','ar']){
    locale=language
    tree=width>1000
    inspector=width>770
    symbolic=true
    tray='Graph'
    selected=[0]
    tool=1
    tab=0
    draw()
    const commands=graphActions()
    for(const mode of ['symbols','labels']){
      if(mode==='labels')togglePresentation()
      const defects=[]
      const panels=ids.map($).filter(visible)
      for(const [i,panel] of panels.entries()){
        const r=panel.getBoundingClientRect()
        if(r.left<-.8||r.right>width+.8||r.top<-.8||r.bottom>height+.8)
          defects.push([panel.id,'bounds',...[r.x,r.y,r.right,r.bottom].map(Math.round)])
        if(panel.scrollWidth-panel.clientWidth>2&&panel.id!=='shelf')
          defects.push([panel.id,'overflow',panel.scrollWidth-panel.clientWidth])
        for(const other of panels.slice(i+1)){
          const o=other.getBoundingClientRect()
          if(Math.min(r.right,o.right)-Math.max(r.left,o.left)>1.1&&
             Math.min(r.bottom,o.bottom)-Math.max(r.top,o.top)>1.1)defects.push([panel.id,'overlap',other.id])
        }
      }
      if(graphActions().join()!=commands.join())defects.push(['different commands'])
      if([...document.querySelectorAll('button,input,textarea')].some(el=>!el.getAttribute('aria-label')))defects.push(['unnamed control'])
      if(document.querySelectorAll('[id]').length!==new Set([...document.querySelectorAll('[id]')].map(el=>el.id)).size)defects.push(['duplicate IDs'])
      if($('labelToggle').getBoundingClientRect().right>width)defects.push(['toggle outside'])
      if(defects.length)report.push({width,height,language,mode,defects})
    }
  }
  return report
}
async function verify(){
  const b=await (process.env.WEBKIT?webkit:chromium).launch(process.env.WEBKIT_PATH&&process.env.WEBKIT?{executablePath:process.env.WEBKIT_PATH}:{})
  const failures=[],requests=[]
  const p=await b.newPage({viewport:{width:1440,height:860},locale:'en-US',offline:!process.env.WEBKIT})
  // WebKit's offline emulation blocks file: itself. Deny external requests explicitly.
  await p.route(/^https?:/,route=>route.abort())
  p.on('pageerror',e=>failures.push(String(e)))
  p.on('request',r=>{if(/^https?:/.test(r.url()))requests.push(r.url())})
  p.setDefaultTimeout(4500)
  const click=id=>p.locator(`[data-action="${id}"]:visible`).first().click()
  const key=k=>p.keyboard.press(k)
  const get=fn=>p.evaluate(fn)
  const fill=async(name,n)=>{await p.getByLabel(name,{exact:true}).fill(String(n));await key('Enter')}
  const shot=async name=>{
    if(!process.env.CAPTURE)return
    await p.mouse.move(1,1)
    await p.screenshot({path:path.join(__dirname,'workbench-'+name+'.jpg'),quality:94})
  }
  try {
    await p.goto(src+'?tray=Graph&lang=en')
    assert.deepEqual(failures,[])
    assert(await get(()=>getComputedStyle($('plate')).backgroundImage.startsWith('url(')))
    const problems=[]
    for(const [width,height] of sizes){
      await p.setViewportSize({width,height})
      problems.push(...await p.evaluate(layoutCases,[width,height]))
    }
    if(problems.length)console.error(JSON.stringify(problems))
    if(process.env.MEASURE)return
    assert.equal(problems.length,0)
    console.log(`${engine} passed ${sizes.length*locales.length*2} viewport, locale and presentation cases`)
    await p.setViewportSize({width:1440,height:860})
    await p.reload()
    await shot('symbols')
    const snapshot=()=>get(()=>JSON.stringify([model,selected,tool,tab,tray,step,run,tick,local,snap,agent,pins,proposal,draft,issue,showPath,tree,inspector,past,future,revision,sourceDraft,promptText]))
    async function swap(){
      const before=await snapshot()
      const prior=await get(()=>symbolic)
      await click('labels')
      assert.equal(await get(()=>symbolic),!prior)
      assert.equal(await snapshot(),before)
    }
    await swap()
    await shot('labels')
    await swap()
    await fill('Start distance',7)
    await fill('Stop distance',4)
    assert.deepEqual(await get(()=>[model.start,model.stop,past.length]),[7,4,2])
    await fill('Stop distance',7)
    assert.equal(await get(()=>model.stop),4)
    await click('applyLink')
    assert.equal(await get(()=>model.link),true)
    assert.match(await p.locator('#overlay').textContent(),/4 m/)
    await click('undo')
    await swap()
    await click('redo')
    assert.equal(await get(()=>model.link),true)
    await p.locator('#tray [data-action="pick:1"]').first().click()
    await click('tab:2')
    assert.equal(await get(()=>current()),1)
    assert.match(await p.locator('#ins').textContent(),/4 m/)
    await click('applyLink')
    await click('closeTray')
    await click('tool:6')
    await p.locator('.hit:not(.drone)').click()
    assert(await get(()=>draft))
    await swap()
    await click('applyLink')
    await click('undo')
    assert.equal(await get(()=>model.link),false)
    await p.locator('.hit:not(.drone)').click()
    await click('agent')
    await p.locator('.hit.drone').click()
    await click('preview')
    await swap()
    await shot('agent')
    assert.equal(await get(()=>proposal),await get(()=>revision))
    await p.getByRole('slider',{name:'Run speed'}).press('ArrowRight')
    assert.match(await p.locator('#result').textContent(),/Scene changed/)
    await click('preview')
    await swap()
    await click('accept')
    assert(await get(()=>model.link&&!agent&&current()===1))
    await click('undo')
    assert.equal(await get(()=>model.link),false)
    await click('agent')
    await p.locator('#request').fill('A draft')
    await key('\\')
    await key('w')
    await key('3')
    assert.equal(await get(()=>promptText),'A draft\\w3')
    await swap()
    assert.equal(await p.locator('#request').inputValue(),'A draft\\w3')
    await click('agent')
    await p.locator('.hit:not(.drone)').click()
    await click('tab:1')
    await click('tool:2')
    await fill('Rotation Z',23.5)
    const control=p.getByLabel('Position X',{exact:true})
    await control.fill('12.125')
    await swap()
    assert.equal(await control.inputValue(),'12.125')
    assert(await get(()=>document.activeElement.dataset.axis==='Position0'))
    await key('Enter')
    assert.equal(await get(()=>value(0,'Position0')),12.125)
    await click('tray:Movement')
    await fill('Jump height value',3.8)
    await swap()
    assert.equal(await get(()=>value(0,'Jump height')),3.8)
    assert.match(await p.locator('.metrics').textContent(),/8.63/)
    await shot('movement')
    await click('tray:Dialogue')
    assert(await p.locator('#doorState .good').count())
    await click('card')
    await swap()
    assert(await p.locator('#doorState .warn').count())
    await click('card')
    await fill('Door radius',1.5)
    assert(await p.locator('#doorState .good').count())
    await p.locator('#proximity').press('ArrowRight')
    assert(await p.locator('#doorState .warn').count())
    await shot('quest')
    await click('closeTray')
    for(const name of ['Assets','Sequencer','Shader','Audio','Script','Diagnostics','Graph']){
      await click('tray:'+name)
      if(name==='Sequencer'){
        await p.locator('#playhead').press('End')
        await click('prev')
        assert.equal(await get(()=>step),238)
      }
      if(name==='Script'){
        await p.locator('#source').fill('func draft():\n    pass')
        await swap()
        await click('saveScript')
        assert.equal(await get(()=>model.script),'func draft():\n    pass')
        await key('Control+z')
        assert.notEqual(await get(()=>model.script),'func draft():\n    pass')
      }
      if(name==='Audio')await click('mute')
      if(name==='Shader')await fill('Roughness value',.6)
      await swap()
      assert.equal(await get(()=>tray),name)
    }
    await click('tray:Diagnostics')
    await click('inspectIssue')
    await swap()
    await click('bind')
    await click('undo')
    assert.equal(await get(()=>model.fixed),false)
    await click('play')
    await click('pause')
    await click('step')
    const playback=await snapshot()
    await key('\\')
    assert.equal(await snapshot(),playback)
    await click('stop')
    await click('menu:language')
    await click('lang:ja')
    assert.equal(await get(()=>locale),'ja')
    await swap()
    await click('menu:language')
    await click('lang:ar')
    await swap()
    await click('tray:Graph')
    await shot('arabic')
    await p.setViewportSize({width:960,height:600})
    await p.reload()
    await click('tree')
    await shot('compact')
    await swap()
    await key('Control+k')
    await p.locator('#find').fill('sequencer')
    await key('Enter')
    assert.equal(await get(()=>tray),'Sequencer')
    await key('Escape')
    await key('g')
    assert(await get(()=>document.body.classList.contains('clean')))
    await key('Escape')
    assert.deepEqual(failures,[])
    assert.deepEqual(requests,[])
    console.log(`${engine} passed offline toggle parity, undo/redo, formulas, manual and agent links, stale previews, drafts, locomotion, door boundary, drawers, diagnostics, playback and search`)
  } finally { await b.close() }
}
verify().catch(e=>{console.error(e);process.exitCode=1})
