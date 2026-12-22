/* Run with node check.cjs and Playwright available. CAPTURE=1 refreshes the image plates. */
const {chromium, webkit} = require('playwright')
const assert = require('node:assert/strict')
const {pathToFileURL} = require('node:url')
const base = pathToFileURL(process.env.STUDY || __dirname + '/index.html').href
const sizes = [[1440,840],[1280,720],[1024,768],[800,600],[844,390],[568,320],[768,1024],[390,844],[360,740],[320,640]]
const view = ([width,height])=>({width,height})
const test = async engine=>{
  const browser = await engine.launch(engine===webkit&&process.env.WEBKIT_PATH ? {executablePath:process.env.WEBKIT_PATH} : {})
  try {
    const p=await browser.newPage({viewport:view(sizes[0]),reducedMotion:'reduce'})
    const errors=[]
    p.on('request',r=>{if(process.env.STUDY&&!r.url().startsWith(base)&&!r.url().startsWith('data:'))errors.push('Non-inline request '+r.url())})
    p.on('pageerror',e=>errors.push(e.message))
    p.on('requestfailed',r=>errors.push(r.url()))
    p.setDefaultTimeout(3000)
    const el=s=>p.locator(s)
    const click=s=>el(s).click()
    const attr=(s,k)=>el(s).getAttribute(k)
    const val=s=>el(s).inputValue()
    const text=s=>el(s).textContent()
    const numeric=async(s,n)=>{await el(s).fill(String(n));await el(s).press('Enter')}
    const ready=()=>p.waitForSelector('#rule .result')
    const shot = async name=>{
      if(!process.env.CAPTURE||engine!==chromium)return
      await p.mouse.move(0,0)
      await p.evaluate(()=>document.activeElement.blur())
      await p.screenshot({path:__dirname+'/'+name+'.jpg',quality:94})
    }
    const status=key=>p.waitForSelector('#trace[data-name="'+key+'"]')
    const tool=k=>click('#tools [data-tool="'+k+'"]')
    const sample=async n=>{
      await el('#sample').evaluate((input,value)=>{
        input.value=value
        input.dispatchEvent(new Event('input',{bubbles:true}))
        input.dispatchEvent(new Event('change',{bubbles:true}))
      },n)
    }
    await p.goto(base+'?lang=en')
    await ready()
    assert.equal(await attr('#labels','aria-pressed'),'false')
    await shot('symbols')
    await click('#labels')
    assert((await text('#readback')).includes('6 m'))
    await shot('labels')
    await click('#rule .group.result [data-select=drone]')
    assert.equal(await attr('#properties','data-actor'),'drone')
    await numeric('#value-threshold',8)
    assert.equal(await val('#prop-threshold'),'8')
    await numeric('#value-gap',4)
    assert.equal(await val('#prop-gap'),'4')
    await click('#labels')
    assert.equal(await val('#value-gap'),'4')
    await numeric('#value-gap',8)
    assert.equal(await val('#value-gap'),'4')
    assert.match(await text('#notice'),/smaller/)
    await numeric('#value-threshold',2)
    assert.equal(await val('#value-threshold'),'8')
    await click('#undo')
    assert.equal(await val('#value-gap'),'3')
    await click('#redo')
    assert.equal(await val('#value-gap'),'4')
    await el('#prop-cruise').fill('7')
    await click('#locale')
    await click('[data-lang=ar]')
    assert.equal(await attr('html','dir'),'rtl')
    assert.equal(await el('#notice').isVisible(),false)
    assert.equal(await val('#prop-cruise'),'7')
    assert.equal(await val('#value-gap'),'4')
    await click('#labels')
    assert.equal(await attr('#test','aria-label'),'اختبار')
    assert.match(await text('#readback'),/المسيّرة/)
    const trigger=await el('#value-threshold').boundingBox(),target=await el('#value-gap').boundingBox()
    assert(trigger.x<target.x,'Spatial expression must preserve order in Arabic')
    await click('#test')
    await status('arrived')
    assert.equal(await text('#actual'),'4 m')
    await sample(8)
    await status('waiting')
    assert.equal(await text('#actual'),'8 m')
    await sample(8.1)
    await status('arrived')
    assert.equal(await text('#actual'),'4 m')
    await click('#end-test')
    await tool('access')
    assert.equal(await attr('#gate','data-name'),'open')
    await sample(2.1)
    assert.equal(await attr('#gate','data-name'),'closed')
    await sample(2)
    assert.equal(await attr('#gate','data-name'),'open')
    await click('#pass')
    assert.equal(await attr('#gate','data-name'),'closed')
    await sample(2.1)
    assert.equal(await attr('#gate','data-name'),'closed')
    await click('#undo')
    await sample(1)
    assert.equal(await attr('#gate','data-name'),'open')
    await click('#reset')
    await shot('access-ar')
    await click('#locale')
    await click('[data-lang=ja]')
    await tool('jump')
    assert.equal(await text('#out-range'),'11.9')
    await numeric('#prop-speed',10)
    assert.equal(await text('#out-range'),'14')
    await el('#prop-speed').fill('11')
    await el('#prop-speed').press('Escape')
    assert.equal(await val('#prop-speed'),'10')
    await click('#test')
    await status('grounded')
    assert.equal(await text('#actual'),'1.4 s')
    await click('#end-test')
    await shot('jump-ja')
    await el('#slide-height').press('ArrowRight')
    assert.equal(await val('#prop-height'),'2.5')
    await click('#undo')
    assert.equal(await val('#prop-height'),'2.4')
    await click('#focus')
    assert.equal(await el('#tools').isVisible(),false)
    await p.keyboard.press('Escape')
    assert.equal(await el('#tools').isVisible(),true)
    await tool('select')
    assert.equal(await el('#rule').isVisible(),false)
    await click('#drone')
    await click('#test')
    assert.equal(await attr('#rule','data-tool'),'follow')
    await click('#end-test')
    await click('#collapse')
    assert.equal(await el('#controls').isVisible(),false)
    await click('#collapse')
    await click('#locale')
    await click('[data-lang=es]')
    assert.equal(await attr('#test','aria-label'),'Probar')
    assert.deepEqual(errors,[])
    console.log(engine.name(),'PASS edits, undo, redo, typed limits, strict follow trigger, stop gap, access truth table, jump math, focus, language switch')

    await p.goto(base+'?lang=en')
    await ready()
    await p.emulateMedia({reducedMotion:'no-preference'})
    await click('#test')
    await p.waitForSelector('#test[data-name=pause]')
    await click('#test')
    const d=await text('#actual')
    await click('#labels')
    assert.equal(await text('#actual'),d)
    await click('#test')
    await status('arrived')
    assert.equal(await text('#actual'),'3 m')
    await p.emulateMedia({reducedMotion:'reduce'})
    console.log(engine.name(),'PASS timed follow, pause and resume across label change')

    if(process.env.STUDY) {
      assert.deepEqual(errors,[])
      assert(await p.evaluate(()=>getComputedStyle(document.getElementById('scene')).backgroundImage.includes('data:image/png')))
      console.log(engine.name(),'PASS standalone build, no external resources')
      return
    }
    const issues=[]
    let count=0
    for(const [width,height] of sizes){
      await p.setViewportSize({width,height})
      for(const lang of ['en','es','ja','ar']){
        await p.goto(base+'?lang='+lang)
        await ready()
        if(width===390&&lang==='en')await shot('compact')
        const result=await p.evaluate(()=>{
          const findings=[]
          const panels=['objects','format','transport','tools','properties','testbench','rule']
          const rect=id=>document.getElementById(id).getBoundingClientRect()
          for(const expanded of [false,true]){
            if(expanded)document.getElementById('labels').click()
            for(const mode of ['select','follow','jump','access']){
              document.querySelector('#tools [data-tool="'+mode+'"]').click()
              const tag=(expanded?'expanded':'symbols')+' '+mode
              const important=panels.filter(id=>rect(id).width>0)
              for(const [i,id] of important.entries()){
                let a=rect(id)
                if(a.x < -1||a.y< -1||a.right>innerWidth+1||a.bottom>innerHeight+1)findings.push([tag,id,'outside'])
                const panel=document.getElementById(id)
                if(panel.scrollWidth>panel.clientWidth+2)findings.push([tag,id,'overflow'])
                for(const other of important.slice(i+1)){
                  const b=rect(other)
                  if(Math.min(a.right,b.right)>Math.max(a.x,b.x)+1&&Math.min(a.bottom,b.bottom)>Math.max(a.y,b.y)+1)
                    findings.push([tag,id,other])
                }
              }
              if(mode!=='select'){
                const ops=[...document.querySelectorAll('#rule > :not(.sentence)')]
                const midpoints=ops.map(o=>o.getBoundingClientRect().y+o.getBoundingClientRect().height/2)
                if(Math.max(...midpoints)-Math.min(...midpoints)>3)findings.push([tag,'wrapped rule'])
              }
              const unnamed=Array.from(document.querySelectorAll('button,input')).filter(b=>b.getClientRects().length&&
                 !b.getAttribute('aria-label')&&!b.innerText.trim())
              if(unnamed.length)findings.push([tag,'unnamed',unnamed.map(b=>b.id)])
              const ids=[...document.querySelectorAll('[id]')].map(e=>e.id)
              if(ids.length!==new Set(ids).size)findings.push([tag,'duplicate id'])
            }
          }
          return findings
        })
        if(result.length)issues.push({width,height,lang,result})
        count+=8
      }
    }
    assert.deepEqual(errors,[])
    if(issues.length)console.log(JSON.stringify(issues))
    assert.equal(issues.length,0)
    console.log(engine.name(),'PASS',count,'combinations of viewport, locale, mode and tool. Named controls, no duplicate IDs or overlapping panels.')
  }finally{await browser.close()}
}
Promise.resolve().then(()=>process.env.WEBKIT!=='only'&&test(chromium)).then(()=>process.env.WEBKIT&&test(webkit)).catch(error=>{console.error(error);process.exitCode=1})
