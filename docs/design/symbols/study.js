'use strict'
const $ = id => document.getElementById(id)
const all = selector => Array.from(document.querySelectorAll(selector))
const icon = name => icons[name]
const params = new URLSearchParams(location.search)
const available = Object.keys(locales)
const preferred = navigator.language.split('-')[0]
let lang = available.includes(params.get('lang')) ? params.get('lang') : available.includes(preferred) ? preferred : 'en'
const label = key => words[key][available.indexOf(lang)]
const smallInspector = matchMedia('(max-width:740px), (max-aspect-ratio:9/10), (max-height:560px) and (orientation:landscape)')
const modes = ['select','jump','follow','access']
let tool = modes.includes(params.get('tool')) ? params.get('tool') : 'follow'
let actor = 'hero'
let expanded = params.get('labels') === '1'
let collapsed = false
const defaults = Object.freeze({speed:8.5, height:2.4, gravity:1, cruise:4, threshold:6, gap:3, radius:2, card:true})
let state = {...defaults}
const past = [], future = []
// Numeric values use SI units. Keep spatial coordinates and math in the same direction in each locale.
const spec = {
  speed:     {icon:'speed', unit:'m/s', min:1, max:14, step:0.1},
  height:    {icon:'jump', unit:'m', min:0.2, max:5, step:0.1},
  gravity:   {icon:'gravity', unit:'×', min:0.2, max:3, step:0.1},
  cruise:    {icon:'flight', unit:'m/s', min:0.5, max:10, step:0.1},
  threshold: {icon:'distance', unit:'m', min:1, max:14, step:0.5},
  gap:       {icon:'follow', unit:'m', min:0.5, max:13.5, step:0.5},
  radius:    {icon:'distance', unit:'m', min:0.5, max:6, step:0.5}
}
const fields = {hero:['speed','height','gravity'], drone:['cruise','threshold','gap']}
const sim = {open:false, running:false, elapsed:0, distance:10, start:10, door:1.5, status:'waiting', last:0}
const rounded = n => Math.round(n*10)/10
const result = () => {
  const time = 2*Math.sqrt(2*state.height/(9.81*state.gravity))
  return {time, range:state.speed*time}
}
const hasAccess = () => state.card && sim.door <= state.radius
const ruleText = () => label(tool+'Rule').replace('{f}',state.threshold).replace('{g}',state.gap).replace('{r}',state.radius)
const describe = (el,name) => {
  el.dataset.name=name
  el.setAttribute('aria-label',label(name))
  const caption=el.querySelector(':scope > .caption')
  if(caption) caption.textContent=label(name)
}
function setIcon(el,name) {
  el.querySelector(':scope > svg')?.remove()
  el.insertAdjacentHTML('afterbegin',icon(name))
  el.firstElementChild.setAttribute('aria-hidden','true')
}
all('[data-icon]').forEach(el=>setIcon(el,el.dataset.icon))
const badge = name => '<button class="reference" data-select="'+name+'" data-name="'+name+'" aria-label="'+label(name)+'"><i class="photo '+name+'"></i></button>'
const caption = name => '<span class="caption">'+label(name)+'</span>'
const glyph = (name,key=name) => '<i data-name="'+key+'" aria-label="'+label(key)+'">'+icon(name)+'</i>'
const operator = key => '<i class="operator" data-name="'+key+'" aria-label="'+label(key)+'">'+icon(key)+'</i>'
const field = (key,range=false) => {
  const {min,max,step,unit}=spec[key]
  const id=(range?'slide-':'value-')+key
  const attrs=' data-key="'+key+'" id="'+id+'" min="'+min+'" max="'+max+'" step="'+step+'" value="'+state[key]+'"'
  if(range) return '<input type="range" data-name="'+key+'" aria-label="'+label(key)+'"'+attrs+'>'
  return '<label class="val" data-name="'+key+'"><input type="number" inputmode="decimal" aria-label="'+label(key)+' ('+unit+')"'+attrs+'><span class="unit">'+unit+'</span></label>'
}
// When a property appears twice, avoid duplicate IDs and keep both controls bound to one value.
function inspector() {
  $('portrait').className='photo '+actor
  $('actor').innerHTML=expanded ? label(actor) : icon(actor==='hero'?'person-standing':'drone')
  describe($('actor'),actor)
  if(smallInspector.matches)collapsed=false
  setIcon($('collapse'),collapsed?'plus':'minus')
  $('controls').hidden=collapsed
  $('collapse').setAttribute('aria-expanded',String(!collapsed))
  describe($('collapse'),collapsed?'expand':'collapse')
  $('controls').innerHTML=fields[actor].map(key=>
    '<div class="prop">'+glyph(spec[key].icon,key)+caption(key)+field(key,true)+field(key).replace('id="value-','id="prop-')+'</div>'
  ).join('')
  $('properties').dataset.actor=actor
}
function diagram() {
  const rule=$('rule')
  rule.hidden=tool==='select'
  rule.dataset.tool=tool
  rule.setAttribute('aria-label',ruleText())
  if(tool==='follow') {
    const pair = (symbol,meaning) => '<div class="relation">'+badge('drone')+glyph(symbol,meaning)+badge('hero')+'</div>'
    rule.innerHTML='<div class="group">'+pair('distance','distance')+caption('further')+
      '<span class="operand" data-name="trigger" dir="ltr">&gt;</span>'+field('threshold')+'</div>'+
      operator('when')+'<div class="group result">'+pair('follow','target')+caption('stopAt')+field('gap')+'</div>'
  } else if(tool==='access') {
    rule.innerHTML='<div class="group">'+
      '<button id="pass" data-name="passAction" aria-pressed="'+state.card+'" data-state="'+state.card+'"></button></div>'+
      operator('and')+'<div id="near" class="group"><div class="relation">'+badge('hero')+
      glyph('distance','atDoor')+glyph('gate','access')+'</div>'+caption('radius')+
      '<span class="operand" dir="ltr">≤</span>'+field('radius')+'</div>'+operator('when')+
      '<div id="gate" class="group result gate" role="status"></div>'
    $('pass').onclick=()=>commit({...state,card:!state.card})
    drawAccess()
  } else if(tool==='jump') {
    const quantity = (key,pic,unit) => '<span class="jumpline">'+glyph(pic,key)+caption(key)+
      '<b dir="ltr"><output id="out-'+key+'"></output> <span class="unit">'+unit+'</span></b></span>'
    rule.innerHTML='<div class="group">'+quantity('speed','speed','m/s')+quantity('height','jump','m')+
      quantity('gravity','gravity','×')+'</div>'+operator('when')+
      '<div class="group result">'+quantity('range','move-horizontal','m')+quantity('time','timer','s')+'</div>'
  } else rule.replaceChildren()
  if(tool!=='select') {
    const sentence=document.createElement('span')
    sentence.className='sentence'
    sentence.dir=lang==='ar'?'rtl':'ltr'
    sentence.id='readback'
    rule.append(sentence)
  }
}
function drawAccess() {
  if(tool!=='access') return
  const active=hasAccess()
  const signature=[state.card,active,sim.door<=state.radius,lang,expanded].join('-')
  if($('gate').dataset.signature===signature)return
  $('gate').dataset.signature=signature
  const card=state.card?'hasCard':'noCard'
  $('pass').setAttribute('aria-pressed',String(state.card))
  $('pass').dataset.state=state.card
  $('pass').innerHTML=icon(state.card?'id-card':'noPass')+caption(card)+'<i class="flag">'+icon(state.card?'circle-check':'circle-x')+'</i>'
  $('pass').setAttribute('aria-label',label('passAction')+' · '+label(card))
  $('gate').innerHTML=icon(active?'lock-open':'lock')+caption(active?'open':'closed')
  $('gate').classList.toggle('closed',!active)
  $('gate').dataset.name=active?'open':'closed'
  $('gate').setAttribute('aria-label',label($('gate').dataset.name))
  $('near').classList.toggle('dim',sim.door>state.radius)
}
function world(){
  for (const key of ['hero','drone']){
    $(key).setAttribute('aria-pressed',String(actor===key))
    all('[data-select="'+key+'"]').forEach(el=>el.setAttribute('aria-pressed',String(actor===key)))
  }
  all('[data-tool]').filter(el=>el.tagName==='BUTTON').forEach(el=>el.setAttribute('aria-pressed',String(tool===el.dataset.tool)))
  $('bond').style.display=tool==='follow'?'':'none'
  $('trajectory').style.display=tool==='jump'?'':'none'
  if(tool==='jump') {
    const jump=result()
    // Uniform diagram scale fits the projected jump in the unoccluded portion of the reference.
    const reach=matchMedia('(max-aspect-ratio: 9/10)').matches?305:410
    const scale=Math.min(40,reach/jump.range,215/state.height)
    const dx=jump.range*scale, dy=state.height*scale
    const d='M796 718 q'+(-dx/2)+' '+(-2*dy)+' '+(-dx)+' 0'
    $('arc').setAttribute('d',d)
    $('arc-under').setAttribute('d',d)
    $('landing').setAttribute('cx',796-dx)
    $('landing').setAttribute('cy',718)
    $('ball').setAttribute('cx',796-dx*sim.elapsed/jump.time)
    $('ball').setAttribute('cy',718-4*dy*(sim.elapsed/jump.time)*(1-sim.elapsed/jump.time))
    const values={...state,time:rounded(jump.time), range:rounded(jump.range)}
    for (const k of ['speed','height','gravity','time','range']) $('out-'+k).textContent=values[k]
  }
}
function updateValues() {
  all('input[data-key]').forEach(el=>{
    const value=state[el.dataset.key]
    if(el.value!==String(value))el.value=value
    if(el.type==='range'){
      el.style.setProperty('--p',100*(value-el.min)/(el.max-el.min)+'%')
      el.setAttribute('aria-valuetext',value+' '+spec[el.dataset.key].unit)
    }
  })
  $('rule').setAttribute('aria-label',ruleText())
  if($('readback'))$('readback').textContent=ruleText()
  $('undo').disabled=!past.length
  $('redo').disabled=!future.length
  $('reset').disabled=Object.keys(defaults).every(k=>defaults[k]===state[k])
  world()
  drawAccess()
  paintTest()
}
function repaint(){
  clearWarning()
  const focus=document.activeElement.id
  hideTip()
  document.documentElement.dir=lang==='ar'?'rtl':'ltr'
  document.documentElement.lang=lang
  document.body.classList.toggle('expanded',expanded)
  $('labels').setAttribute('aria-pressed',String(expanded))
  $('labels').innerHTML=(expanded?icon('shapes'):'<b dir="ltr">Aa</b>')+'<span class="caption"></span>'
  $('labels').dataset.name=expanded?'symbols':'showLabels'
  $('languages').innerHTML=available.map(code=>
    '<button lang="'+code+'" data-lang="'+code+'" aria-pressed="'+(lang===code)+'">'+locales[code]+(lang===code?icon('check'):'')+'</button>').join('')
  all('[data-lang]').forEach(button=>button.onclick=()=>{
    lang=button.dataset.lang
    hideLanguages()
    repaint()
    $('locale').focus({preventScroll:true})
  })
  all('[data-name]').filter(el=>!el.closest('#rule,#controls')).forEach(el=>describe(el,el.dataset.name))
  inspector()
  diagram()
  updateValues()
  if(focus&&$(focus)&&document.activeElement!==$(focus))$(focus).focus({preventScroll:true})
}
let messageTimer
function clearWarning() {
  clearTimeout(messageTimer)
  $('notice').hidden=true
  $('notice').textContent=''
}
function warn(key) {
  $('notice').textContent=label(key)
  $('notice').hidden=false
  clearTimeout(messageTimer)
  messageTimer=setTimeout(()=>$('notice').hidden=true,2700)
}
function replaceModel(next){
  clearWarning()
  state=next
  stop()
  updateValues()
}
function commit(next,previous=state) {
  if(Object.keys(next).some(k=>previous[k]!==next[k])) {
    past.push(previous)
    future.length=0
  }
  replaceModel(next)
}
function historyMove(src,dest) {
  if(!src.length)return
  dest.push(state)
  replaceModel(src.pop())
}
function validChange(el) {
  const k=el.dataset.key
  const v=el.valueAsNumber
  if(!el.validity.valid||!Number.isFinite(v)){warn('bounds');return null}
  const next={...state,[k]:v}
  if(next.threshold<=next.gap){warn('fixed');return null}
  return next
}
let scrub=null
document.addEventListener('input',e=>{
  const el=e.target
  if(el.type!=='range'||!el.dataset.key)return
  if(!scrub||scrub.el!==el)scrub={el,previous:{...state}}
  const next=validChange(el)
  if(next)state=next
  stop()
  updateValues()
})
document.addEventListener('change',e=>{
  const el=e.target
  if(!el.dataset.key)return
  const next=validChange(el)
  if(next)commit(next,scrub?.el===el?scrub.previous:state)
  else updateValues()
  scrub=null
})
$('undo').onclick=()=>historyMove(past,future)
$('redo').onclick=()=>historyMove(future,past)
$('reset').onclick=()=>commit({...defaults})
$('labels').onclick=()=>{expanded=!expanded;repaint()}
$('collapse').onclick=()=>{collapsed=!collapsed;inspector();updateValues()}
function choose(name) {
  actor=name
  if(actor==='drone'&&['jump','access'].includes(tool))switchTool('follow')
  else {inspector();updateValues()}
}
function switchTool(mode) {
  stop()
  tool=mode
  sim.open=mode==='access'
  if(['jump','access'].includes(mode))actor='hero'
  repaint()
  $('announce').textContent=ruleText()
}
for(const n of ['hero','drone']){
  $(n).onclick=()=>choose(n)
}
document.addEventListener('click',event=>{
  const button=event.target.closest('[data-select]')
  if(button)choose(button.dataset.select)
})
for(const event of ['pointerover','focusin','pointerout','focusout']){
  document.addEventListener(event,e=>{
    const ref=e.target.closest('[data-select]')
    if(ref)$(ref.dataset.select).classList.toggle('highlight',['pointerover','focusin'].includes(event))
  })
}
all('#tools button').forEach(b=>b.onclick=()=>switchTool(b.dataset.tool))
function hideLanguages(){
  $('languages').hidden=true
  $('locale').setAttribute('aria-expanded','false')
}
$('locale').onclick=()=>{
  if(!$('languages').hidden){hideLanguages();return}
  $('languages').hidden=false
  $('locale').setAttribute('aria-expanded','true')
  $('languages').querySelector('[aria-pressed=true]').focus({preventScroll:true})
}
function clean() {
  const cleanMode=document.body.classList.toggle('clean')
  hideLanguages()
  hideTip()
  describe($('focus'),cleanMode?'restore':'focus')
}
$('focus').onclick=clean
function stop() {
  sim.running=false
  sim.elapsed=0
  sim.distance=sim.start
  sim.status='ready'
}
function start(){
  if(tool==='select')switchTool(actor==='hero'?'jump':'follow')
  stop()
  sim.open=true
  if(tool==='access')sim.door=8
  if(tool==='follow'&&sim.distance<=state.threshold)sim.status='waiting'
  if(tool==='jump'||tool==='access'||(tool==='follow'&&sim.distance>state.threshold)) {
    sim.running=true
    sim.status=tool==='jump'?'airborne':'approaching'
    sim.last=performance.now()
    schedule()
  }
  paintTest()
  world()
}
let frame=0
function schedule(){
  if(!frame)frame=requestAnimationFrame(advance)
}
function advance(now) {
  frame=0
  if(!sim.running)return
  const dt=matchMedia('(prefers-reduced-motion: reduce)').matches ? 60 : Math.max(0,Math.min(.1,(now-sim.last)/1000))
  sim.last=now
  if(tool==='access'){
    sim.door=Math.max(0.5,sim.door-dt*state.speed)
    if(sim.door===0.5){sim.running=false;sim.status='arrived'}
    drawAccess()
  }
  if(tool==='follow'){
    sim.distance=Math.max(state.gap,sim.distance-dt*state.cruise)
    if(sim.distance===state.gap){sim.running=false;sim.status='arrived'}
  }
  if(tool==='jump'){
    const time=result().time
    sim.elapsed=Math.min(time,sim.elapsed+dt)
    if(sim.elapsed>=time){sim.running=false;sim.status='grounded'}
    world()
  }
  paintTest()
  if(sim.running)schedule()
}
function paintTest() {
  $('testbench').hidden=!sim.open
  const isJump=tool==='jump',isDoor=tool==='access'
  const resumable=['airborne','approaching'].includes(sim.status)
  const op=sim.running?'pause':resumable?'resume':'test'
  if($('test').dataset.name!==op)setIcon($('test'),sim.running?'pause':'play')
  describe($('test'),op)
  if(!sim.open)return
  const amount=isDoor?sim.door:isJump?sim.elapsed:sim.distance
  const max=isJump?result().time:isDoor?8:16
  const key=isJump?'time':isDoor?'atDoor':'separation'
  const status=isDoor?(hasAccess()?'open':'closed'):resumable&&!sim.running?'pause':sim.status
  const guide=isDoor?state.radius:isJump?max:state.threshold
  const sample=$('sample')
  const signature=[lang,tool,expanded,status,sim.running].join('-')
  if($('testbench').dataset.signature!==signature){
    $('testbench').dataset.signature=signature
    setIcon($('sim-icon'),isJump?'timer':'ruler')
    $('sim-text').textContent=expanded?label(key):''
    $('origin').innerHTML=icon(isDoor?'gate':isJump?'jump':'person-standing')
    $('marker').innerHTML=icon(isDoor?'person-standing':isJump?'dot':'drone')
    $('trace').innerHTML=icon(({pause:'pause',ready:'play',waiting:'pause',approaching:'follow',arrived:'circle-check',open:'lock-open',closed:'lock',grounded:'circle-check',airborne:'jump'})[status])+
        (expanded?label(status):'<span class="sr">'+label(status)+'</span>')
    $('trace').dataset.name=status
    $('sim-icon').dataset.name=key
    sample.setAttribute('aria-label',label(isJump?'time':'sample'))
    $('restart').hidden=isDoor
  }
  sample.max=max
  sample.step=isJump?'any':'0.1'
  sample.value=amount
  const text=rounded(amount)+(isJump?' s':' m')
  $('actual').textContent=text
  sample.setAttribute('aria-valuetext',text)
  $('marker').style.left=100*amount/max+'%'
  $('guide').style.left=100*guide/max+'%'
  $('destination').hidden=isDoor||isJump
  $('destination').style.left=100*state.gap/max+'%'
}
$('sample').oninput=e=>{
  sim.running=false
  const v=e.target.valueAsNumber
  if(tool==='access'){sim.door=v;sim.status='waiting';drawAccess()}
  else if(tool==='follow'){sim.start=v;sim.distance=v;sim.status='waiting'}
  else {sim.elapsed=v;sim.status=v>=result().time?'grounded':'airborne';world()}
  paintTest()
}
$('sample').onchange=()=>{if(tool==='follow')start()}
$('test').onclick=()=>{
  if(sim.running){sim.running=false;paintTest()}
  else if(['airborne','approaching'].includes(sim.status)){sim.last=performance.now();sim.running=true;schedule();paintTest()}
  else start()
}
$('restart').onclick=start
$('end-test').onclick=()=>{sim.open=false;stop();paintTest();world()}
let tipTimer
function hideTip(){clearTimeout(tipTimer);$('tip').hidden=true}
function tip(el,ms){
  hideTip()
  if(!el||!el.dataset.name||el.matches('.hit,aside,section,nav'))return
  tipTimer=setTimeout(()=>{
    if(!el.isConnected||!el.getClientRects().length)return
    const t=$('tip')
    t.textContent=label(el.dataset.name)
    t.hidden=false
    const r=el.getBoundingClientRect()
    t.style.left=Math.min(innerWidth-t.offsetWidth-8,Math.max(8,r.left+(r.width-t.offsetWidth)/2))+'px'
    t.style.top=(r.bottom+t.offsetHeight+10<innerHeight?r.bottom+7:r.top-t.offsetHeight-7)+'px'
  },ms)
}
document.addEventListener('pointerover',e=>{if(e.pointerType!=='touch')tip(e.target.closest('[data-name]'),450)})
document.addEventListener('pointerout',hideTip)
document.addEventListener('focusin',e=>{if(e.target.matches(':focus-visible'))tip(e.target.closest('[data-name]'),180)})
document.addEventListener('focusout',hideTip)
document.addEventListener('pointerdown',e=>{
  hideTip()
  if(!e.target.closest('#locale,#languages'))hideLanguages()
})
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'){
    if(e.target.matches('input[data-key]')){e.target.value=state[e.target.dataset.key];e.target.blur()}
    else if(!$('languages').hidden){hideLanguages();$('locale').focus()}
    else if(document.body.classList.contains('clean'))clean()
    else if(sim.open)$('end-test').click()
    else switchTool('select')
    hideTip()
    return
  }
  if(e.target.matches('input')||e.altKey||e.repeat)return
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='z'){
    e.preventDefault()
    $(e.shiftKey?'redo':'undo').click()
    return
  }
  if(e.ctrlKey||e.metaKey)return
  if(e.code==='KeyG'){clean();return}
  if(document.body.classList.contains('clean'))return
  if(e.code==='Backslash')$('labels').click()
  if(/^Digit[1-4]$/.test(e.code))switchTool(modes[Number(e.code[5])-1])
})
smallInspector.addEventListener('change',()=>{inspector();updateValues()})
window.addEventListener('resize',()=>{hideTip();world()})
switchTool(tool)
