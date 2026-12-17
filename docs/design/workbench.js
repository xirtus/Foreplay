
'use strict'
// One command surface. Only the presentation class changes when labels are toggled.
const $ = id => document.getElementById(id)
const params = new URLSearchParams(location.search)
const preferred = params.get('lang') || navigator.language.split('-')[0]
let locale = Object.hasOwn(workbenchLanguages, preferred) ? preferred : 'en'
let symbolic = params.get('labels') !== '1'
const t = name => labelFor(name,locale)
const escapeHTML = v => String(v).replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const svg = key => {
  if (!icons[key]) throw Error('Missing Worldcraft icon '+key)
  return icons[key].replace('<svg','<svg focusable="false" aria-hidden="true"')
}
const gap = '<span class="fill"></span>'
const sep = '<i class="sep" aria-hidden="true"></i>'
const wordsOnly = (name,extra='') => `<span class="caption ${extra}" dir="auto">${escapeHTML(name)}</span>`
const tip = name => `title="${escapeHTML(name)}" aria-label="${escapeHTML(name)}" data-tip="${escapeHTML(name)}"`
const glyph = (key,name) => `<i class="glyph" role="img" ${tip(t(name))}>${svg(key)}</i>`
function button(id,key,name,{css='',active,disabled=false,hint='',content,raw=false}={}){
  const text = raw ? name : t(name)
  const title = hint ? t(hint) : text
  const pressed = active === undefined ? '' : `aria-pressed="${active}"`
  const inside = content ?? (key ? svg(key) : '') + wordsOnly(text)
  return `<button data-action="${id}" class="${css} ${active?'on':''}" ${tip(title)} ${pressed} ${disabled?'disabled':''}>${inside}</button>`
}
const closeButton = (id,name='Close') => button(id,'x',name,{css:'bare'})
const objs = ['Hero','Scout drone','Patrol path','Rooftop','Sky light','Camera 01']
const objectGlyph = ['person-standing','drone','spline','box','sun','video']
const tools = ['Select','Move','Rotate','Scale','Paint','Path','Link']
const toolGlyph = ['mouse-pointer-2','move','rotate-3d','scaling','brush','spline','cable']
const shortcuts = 'QWERBPL'
const trays = {Assets:'folder-open', Graph:'workflow', Sequencer:'clapperboard', Shader:'blend', Audio:'audio-lines', Script:'code-xml', Diagnostics:'activity', Agent:'sparkles'}
const panels = {...trays, Movement:'footprints', Dialogue:'messages-square'}
const scenarios = ['Hero · Locomotion','Empty selection','Mixed values','Locked selection','Missing reference','Spline editing','Stale agent preview','Paused test','Movement details','Quest flow']
const properties = {
  'Run speed':['speed',8.5,14,'m/s'], 'Jump height':['jump',2.4,5,'m'], Gravity:['gravity',1,3,'×',.1],
  Acceleration:['chevrons-right',12,30,'m/s²'], Braking:['chevrons-left',8,22,'m/s²'], 'Air control':['wind',.3,1,'×'],
  Cruise:['flight',12,20,'m/s'], Altitude:['altitude',3,10,'m'], 'Bank limit':['rotate-cw',24,60,'°'],
  Width:['move-horizontal',2,10,'m'], Smoothing:['spline',.5,1,'×'], Intensity:['sun',4,10,'lx'],
  'Focal length':['ruler',35,100,'mm',1], Roughness:['droplet',.25,1,'×'], Metallic:['blend',.7,1,'×'],
  Ambient:['wind',55,100,'%'], Effects:['audio-lines',80,100,'%'], Music:['music-2',65,100,'%']
}
const sets = [['Run speed','Jump height','Gravity'], ['Cruise','Altitude','Bank limit'], ['Width','Smoothing'], [], ['Intensity'], ['Focal length']]
const base = [[14.5,2,-2.3],[18,5,-4],[0,0,0],[0,0,0],[0,10,0],[10,3,7]]
const axes = {Position:['move','m'],Rotation:['rotate-3d','°'],Scale:['scaling','']}
const defaults = {props:{},link:false,fixed:false,start:6,stop:3,radius:2,card:true,muted:false,
  script:'func on_patrol_complete():\n    scout.return_to(hero)\n'}
let model = structuredClone(defaults)
const past = [], future = []
let revision=0, selected=[0], tool=1, tab=0, popup='', run='', tick=0, local=false, snap=1
let tray = Object.hasOwn(panels,params.get('tray')) && params.get('tray') !== 'Agent' ? params.get('tray') :
  (!params.has('tray') && innerWidth>=1000 && innerHeight>=640 ? 'Graph' : '')
let agent=false, pins=[], proposal=null, draft=false, tree=innerWidth>1000, step=0, issue=false, showPath=false
let inspector=innerWidth>770, proximity=1.5, sourceDraft=model.script
let promptText='Have the drone follow the hero'
const current = () => selected[0]
const many = () => selected.length>1
const locked = () => selected.includes(3)
const value = (id,name,initial=properties[name]?.[1]) => model.props[id+':'+name] ?? initial
const portrait = i => i<2 ? `<i aria-hidden="true" class="photo ${i?'scout':'hero'}"></i>` : svg(objectGlyph[i])
const objectButton = (i,css='reference',action='pick',active=selected.includes(i)) =>
  button(action+':'+i,'',objs[i],{css,raw:true,active,content:portrait(i)+wordsOnly(objs[i])+(i===3?svg('lock'):'')})
function edit(change){
  const before=structuredClone(model)
  change()
  if(JSON.stringify(before)!==JSON.stringify(model)){
    past.push(before)
    future.length=0
    revision++
  }
  draw()
}
function historyStep(undo){
  const from=undo?past:future
  if(!from.length) return
  const previousScript=model.script
  ;(undo?future:past).push(model)
  model=from.pop()
  if(sourceDraft===previousScript) sourceDraft=model.script
  revision++
  draw()
}
function note(text=''){ $('status').textContent=t(text) }
function closePop(){ popup=''; $('popup').replaceChildren() }
function pick(i,shift=false){
  closePop()
  if(agent && i>=0){
    pins=pins.includes(i)?pins.filter(j=>j!==i):[...pins,i]
    proposal=null
    draw()
    return
  }
  if((tool===4 && i!==3)||(tool===5 && i!==2)||(tool===6 && i<0)) tool=0
  if(tool===6 && selected.length===1 && i>=0 && i!==current()){
    if(![0,1].includes(i)||![0,1].includes(current())){
      note('Incompatible target · Choose Hero and Scout drone')
      return
    }
    tab=2; tool=0; issue=false; showPath=false; draft=true
    note()
    draw()
    return
  }
  selected=i<0?[]:shift?(selected.includes(i)?selected.filter(j=>j!==i):[...selected,i]):[i]
  draft=false
  issue=false
  tab=0
  showPath=i===2
  note()
  draw()
}
function setTool(i){
  if(run)return
  if(i===6 && (!selected.length||many()||current()>1)){note('Follow link requires Hero or Scout drone');return}
  if(agent) {agent=false;proposal=null}
  tool=i
  closePop()
  note()
  draft=false
  if(i===5){selected=[2];showPath=true;tab=0}
  if(i===4){selected=[3];tab=0;showPath=false}
  if(i===6)note(t('Link from')+' '+objs[current()]+' · '+t('Pick target or Esc'))
  draw()
}
function renderToggle(){
  const el=$('labelToggle')
  if(!el)return
  const text=t(symbolic?'Show labels':'Show symbols')
  el.title=el.dataset.tip=el.ariaLabel=text+'  ·  \\'
  el.setAttribute('aria-pressed',String(!symbolic))
  el.innerHTML=symbolic?'<b class="aa">Aa</b>':svg('shapes')+wordsOnly(t('Symbols'))
}
function togglePresentation(){
  hideTip()
  symbolic=!symbolic
  document.body.classList.toggle('symbolic',symbolic)
  renderToggle()
  const option=$('popup').querySelector('[data-action="labels"]')
  if(option)option.outerHTML=button('labels','shapes',symbolic?'Show labels':'Show symbols',{css:'entry'})
  fit()
}
function topBar(){
  $('file').innerHTML=button('menu:scene','box','Scene and scenarios',{css:'sceneMenu',content:svg('box')+wordsOnly('Rooftop')+(past.length?'<i class="dirty"></i>':'')+svg('chevron-down')})+sep+
    button('tree','layers','Scene tree',{css:'secondary',active:tree})+button('menu:search','search','Find tools',{css:'secondary',hint:'Find tools · ⌘K'})
  if(run){
    $('options').innerHTML=`<b class="playState">${t(run)} · ${tick}f</b>`+
      button('pause',run==='Paused'?'play':'pause',run==='Paused'?'Resume':'Pause')+
      button('step','step-forward','Step',{hint:'Advance one frame',disabled:run!=='Paused'})+
      button('stop','square','Stop',{css:'stop'})
  } else {
    const grid=['Off','0.5 m','1 m','5 m'][snap]
    const opt=tool===4?'Surface paint':tool===5?'Patrol path':tools[tool]
    let options=button('undo','undo-2','Undo',{css:'bare',disabled:!past.length})+
      button('redo','redo-2','Redo',{css:'bare',disabled:!future.length})+sep+
      `<b class="currentTool">${glyph(toolGlyph[tool],opt)}${wordsOnly(t(opt))}</b>`
    if(tool<4){
      options+=button('local',local?'box':'globe',local?'Local':'World',{active:local})+
        button('snap','grid-3x3','Translation snap',{active:!!snap,content:svg('grid-3x3')+(snap?`<span class="stat">${grid}</span>`:wordsOnly(t('Off')))})
    } else if(tool===5)options+=pathToggle()
    else if(tool===4)options+=`<span class="warn">${svg('lock')}${wordsOnly(t('Locked layer'))}</span>`
    $('options').innerHTML=options+sep+button('play','play','Play',{css:'primary',hint:'Preview test controls'})
  }
  $('view').innerHTML=button('menu:view','view','Perspective',{css:'viewportMenu',hint:'View controls',content:svg('view')+wordsOnly(t('Perspective'))+svg('chevron-down')})+
    button('inspector','panel-right','Inspector',{css:'secondary',active:inspector})+
    button('clean','maximize','Clean view',{css:'secondary',hint:'Clean view · G'})+sep+
    button('menu:language','languages','Language',{css:'bare'})+
    '<button id="labelToggle" data-action="labels" aria-keyshortcuts="Backslash"></button>'
  renderToggle()
  $('rail').innerHTML=tools.map((name,i)=>(i===4?'<hr>':'')+
    button('tool:'+i,toolGlyph[i],name,{active:tool===i,hint:name+' · '+shortcuts[i]})).join('')+
    '<hr>'+button('tray:Assets','plus','Add',{hint:'Add from assets'})
  $('shelf').innerHTML=Object.entries(trays).map(([name,key])=>(name==='Agent'?sep:'')+
    button(name==='Agent'?'agent':'tray:'+name,key,name,{active:tray===name||(name==='Agent'&&agent),css:name==='Agent'?'agentButton':''})).join('')
}
function trees(){
  $('tree').hidden=!tree
  $('tree').innerHTML=`<header>${glyph('list-tree','Scene')}${wordsOnly(t('Scene'))}${gap}<small>${objs.length}${wordsOnly(' '+t('objects'))}</small></header>`+
    objs.map((_,i)=>objectButton(i,'node')).join('')
}
function scene(){
  const i=current(), wire=model.link||draft||proposal!==null
  const [x,y]=i===1?[646,233]:[500,473]
  const g=tool===1?'<path d="M0 0V-55m-4 8 4-8 4 8" stroke="#59ffa6"/><path d="M0 0l48 16m-6-6 6 6-9 1" stroke="#ff7678"/><path d="M0 0l-48 16m6-6-6 6 9 1" stroke="#5cb4ff"/>':
    tool===2?'<ellipse rx="45" ry="16" stroke="#74ffae"/><ellipse rx="17" ry="44" stroke="#ff7171"/>':
    tool===3?'<rect x="-24" y="-24" width="48" height="48" stroke="#81dafe"/>':''
  $('plate').innerHTML=[0,1].map(j=>
    `<button aria-label="${objs[j]}" data-action="pick:${j}" data-hit="${j}" class="hit ${j?'drone':''} ${selected.includes(j)?'chosen':''} ${agent&&pins.includes(j)?'pinned':''}"></button>`).join('')+
    '<svg id="overlay" viewBox="0 0 1000 600" preserveAspectRatio="none" fill="none" aria-hidden="true">'+
    (!many()&&i<2?`<g transform="translate(${x} ${y})" stroke-width="2">${g}</g>`:'')+
    (wire?`<path d="M631 219Q552 161 504 243" stroke="#96f6ff" stroke-width="1.6" ${!model.link?'stroke-dasharray="5 4"':''}/><path d="m503 234 1 9 8-4" stroke="#96f6ff" stroke-width="2"/><text x="542" y="185"><tspan class="caption">${t('Follow')} · </tspan>${model.stop} m</text>`:'')+
    (showPath?'<path d="M220 465 C340 350 470 560 610 432 S700 435 810 477" stroke="#72e8ff" stroke-width="2"/>'+
      [[220,465],[610,432],[810,477]].map(([x,y])=>`<circle cx="${x}" cy="${y}" r="5" fill="white" stroke="#24addd" stroke-width="2"/>`).join(''):'')+
    '</svg>'
}

// The property key, target and constraints stay independent of the displayed caption.
function prop(name,id=current()){
  const [key,initial,max,unit,min=0]=properties[name]
  const n=value(id,name,initial)
  const attr=`data-prop="${name}" data-object="${id}" min="${min}" max="${max}" step="0.1" value="${n}"`
  return `<div class="row property">
    <span class="propertyName">${glyph(key,name)}${wordsOnly(t(name))}</span>
    <input type="range" ${tip(t(name))} ${attr}>
    <input class="num" type="number" ${tip(t(name+' value'))} ${attr}><small>${unit}</small>
  </div>`
}
function transform(kind){
  const [key,unit]=axes[kind]
  return `<h4>${glyph(key,kind)}${wordsOnly(t(kind))}${unit?`<small>${unit}</small>`:''}</h4>
    <div class="axis row">${['X','Y','Z'].map((a,j)=>{
      const values=selected.map(i=>value(i,kind+j,kind==='Position'?base[i][j]:kind==='Scale'?1:0))
      const n=new Set(values).size===1?values[0]:''
      return `<label>${a}<input data-axis="${kind+j}" ${tip(t(kind+' '+a))} type="number" step="any" placeholder="—" value="${n}"></label>`
    }).join('')}</div>`
}
function pathToggle(){
  return button('path',showPath?'eye-off':'eye',showPath?'Hide path':'Show path',{active:showPath})
}
function linkButton(inGraph){
  return button('applyLink',model.link?'unlink':'link-2',
    inGraph?(model.link?'Remove link':'Connect follow'):(model.link?'Disconnect':'Apply link'),{css:model.link?'remove':'on'})
}
function inspect(){
  const h=$('ins'), i=current()
  h.hidden=!inspector
  if(!selected.length){
    h.innerHTML=`<header>${svg('globe')} Rooftop</header><hr><h4>${glyph('settings-2','World settings')}${wordsOnly(t('World settings'))}</h4>
      <p class="dim">${t('6 objects · No selection')}</p>`+button('selectAll','layers','Select all editable',{css:'wide'})
    return
  }
  const name=many()?selected.length+' '+t('selected'):objs[i]
  const type=many()?t('Shared properties'):t(['Character','Flying actor','Spline','Mesh','Light','Camera'][i])+' · '+t('Instance')
  let content=`<header>${many()?svg('layers'):portrait(i)}
    <div class="objectName"><b>${name}</b><small class="caption" dir="auto">${type}</small></div>${gap}
    ${button('ask','sparkles','Ask about selection',{css:'bare agentButton'})}</header>`
  if(locked()){
    content+=`<hr><p class="warn">${svg('lock')} ${t('Architecture is locked')}</p>
      <p class="dim">${t('Rooftop belongs to a read-only layer. No changes applied.')}</p>`+
      (many()?button('exclude','list-filter','Exclude locked objects',{css:'wide explain'}):
        button('reveal','layers','Show scene tree',{css:'wide'}))
  } else if(many()){
    content+='<hr>'+transform('Position')+`<p class="dim">${t('Each edited axis replaces that coordinate on all selected objects. Mixed values stay unchanged until edited.')}</p>`+
      button('clear','x','Clear selection',{css:'wide'})
  } else {
    content+='<div class="tabs row">'+['Essentials','Details','Links'].map((name,j)=>
      button('tab:'+j,['zap','sliders-horizontal','cable'][j],name,{active:tab===j})).join('')+'</div>'
    if(tab===2){
      if(issue&&!model.fixed)content+=`<p class="warn">${svg('triangle-alert')} ${t('Missing target · Patrol route')}</p>`+
        button('bind','route','Bind Patrol path',{css:'wide explain'})
      if(model.fixed&&i===1)content+='<p>'+t('Patrol')+' → Patrol path</p>'
      if(i<2&&(model.link||draft)){
        content+=`<div class="relation row">${portrait(1)}${glyph('follow','Follow')}${portrait(0)}<b>${model.stop} m</b></div>`+
          `<p class="caption">Scout drone · ${t('Follow')} Hero</p><div class="actions">`+linkButton(false)+'</div>'
      }else{
        content+=`<div class="row muted">${glyph('unlink','No follow link')}${wordsOnly(t('No follow link'))}</div>`
      }
      content+='<div class="actions">'+button('tool:6','cable','Pick link target')+
        button('tray:Graph','workflow','Open graph',{active:tray==='Graph'})+'</div>'
    }else{
      const kind=tool===2?'Rotation':tool===3?'Scale':'Position'
      content+=(tab===1?Object.keys(axes):[kind]).map(transform).join('')
      const section=['Locomotion','Flight','Patrol','Surface','Atmosphere','Lens'][i]
      content+=`<hr><header class="sectionName">${glyph(['footprints','flight','route','box','sun','video'][i],section)}${wordsOnly(t(section))}${gap}</header>`
      content+=tray==='Movement'&&i===0 ? '<div class="row muted">'+glyph('user-round','Override')+wordsOnly(t('Instance override'))+'</div>' :
        sets[i].map(n=>prop(n)).join('')
      if(i===0)content+='<div class="actions">'+
        button('tray:Movement','activity','Movement profile',{active:tray==='Movement'})+
        button('tray:Dialogue','messages-square','Dialogue & quests',{active:tray==='Dialogue'})+'</div>'
      if(i===2)content+='<div class="actions">'+pathToggle()+'</div>'
      if(i===1&&!model.fixed)content+=button('issue','triangle-alert','Missing patrol target',{css:'wide warn explain'})
    }
  }
  h.innerHTML=content
}
function ruleNumber(key,name,min,max){
  return `<label class="value">${wordsOnly(t(name))}<input class="num" type="number" ${tip(t(name))}
    data-rule="${key}" min="${min}" max="${max}" step="0.5" value="${model[key]}"><small>m</small></label>`
}
function graph(){
  return `<div class="row formula" dir="ltr">
    <div class="group row">${objectButton(1)}${glyph('distance','Distance')}${objectButton(0)}
      <b class="operator">&gt;</b>${ruleNumber('start','Start distance',1,14)}</div>
    ${glyph('when','then')}
    <div class="group row">${objectButton(1)}${glyph('follow','Follow')}${objectButton(0)}
      ${ruleNumber('stop','Stop distance',.5,13.5)}</div>${linkButton(true)}
  </div>`
}
function dialogue(){
  return `<div class="row quest"><div class="group row">${glyph('messages-square','On talk')}${wordsOnly(t('On talk'))}${objectButton(0)}</div>
    ${glyph('when','then')}<div class="group row">${glyph('flag','Quest')} Lost signal</div>
    ${glyph('when','then')}${button('locate','drone','Locate drone',{css:'on'})}</div>
    <div class="row formula door" dir="ltr">${button('card',model.card?'id-card':'noPass','Keycard',{active:model.card})}
      ${glyph('and','and')}<div class="group row">${objectButton(0)}${glyph('distance','Distance')}${glyph('gate','Door')}
      <b class="operator">≤</b>${ruleNumber('radius','Door radius',.5,6)}</div>${glyph('when','then')}
      <span id="doorState" aria-live="polite"></span>${gap}
      <label class="row">${glyph('ruler','Test distance')}<input id="proximity" aria-label="${t('Test distance')}" type="range" min="0" max="8" step=".1" value="${proximity}"><output></output></label>
    </div>`
}
function doorResult(){
  const open=model.card&&proximity<=model.radius
  const label=t(open?'Open':'Closed')
  $('doorState').innerHTML=`<b class="row ${open?'good':'warn'}" ${tip(label)}>${svg(open?'door-open':'door-closed')}${wordsOnly(label)}</b>`
  $('proximity').nextElementSibling.textContent=proximity+' m'
}
function movement(){
  const speed=value(0,'Run speed'), jump=value(0,'Jump height'), gravity=value(0,'Gravity')*9.81
  const v=Math.sqrt(2*gravity*jump), time=2*v/gravity
  return `<div class="columns">
    <div>${sets[0].map(n=>prop(n,0)).join('')}</div>
    <div>${['Acceleration','Braking','Air control'].map(n=>prop(n,0)).join('')}</div>
    <div class="metrics">${[
      ['jump','Jump speed',v,'m/s'],['timer','Time airborne',time,'s'],['move-horizontal','Horizontal range',speed*time,'m']
    ].map(([key,label,n,u])=>`<div class="row">${glyph(key,label)}${wordsOnly(t(label))}${gap}<b>${n.toFixed(2)}</b><small>${u}</small></div>`).join('')}</div>
  </div>`
}
function sequencer(){
  return `<div class="timeline">${['Camera · 01','Hero · Run','Scout · Flight','Ambient'].map((n,j)=>
    `<div class="track"><span class="row">${glyph(['video','speed','flight','audio-lines'][j],n)}${wordsOnly(n)}</span>
    <div class="lane"><div class="clip" style="margin-left:${j*8}%;width:${78-j*3}%;background:${['#267898','#795abc','#9a416e','#95602e'][j]}">
    <i></i><i></i><i></i><i></i></div></div></div>`).join('')}
    <input id="playhead" type="range" aria-label="${t('Timeline')}" min="0" max="239" value="${step}"></div>`
}
function drawer(){
  const el=$('tray')
  el.dataset.name=tray
  if(!tray){el.replaceChildren();return}
  let body='', tools=''
  switch(tray){
    case 'Sequencer':
      body=sequencer()
      tools=button('prev','step-back','Previous frame',{css:'bare'})+`<small id="frame">${step}f / 240f</small>`+
        button('next','step-forward','Next frame',{css:'bare'})
      break
    case 'Assets':
      body='<div class="assets">'+['Hero rig','Scout mesh','Patrol curve','Roof tile','Sky preset','Camera rig'].map((n,i)=>
        button('asset:'+i,'',n,{css:'asset',active:selected.includes(i),content:portrait(i)+wordsOnly(t(n))})).join('')+'</div>'+
        `<p class="dim caption">${t('Scene assets · Select to locate an instance')}</p>`
      break
    case 'Graph': body=graph();break
    case 'Dialogue': body=dialogue();break
    case 'Movement': body=movement();break
    case 'Shader':
      body=`<div class="row material"><div class="swatch" style="--rough:${value('material','Roughness')};--metal:${value('material','Metallic')}"></div>
        <b>Roof tile <small> / ${t('Material preview')}</small></b>${gap}
        <div>${['Roughness','Metallic'].map(n=>prop(n,'material')).join('')}</div></div>`
      break
    case 'Audio':
      tools=button('mute',model.muted?'volume-x':'volume-2',model.muted?'Unmute':'Mute',{active:model.muted})
      body='<div class="columns audio">'+['Ambient','Effects','Music'].map(n=>prop(n,'mixer')).join('')+'</div>'
      break
    case 'Script':
      tools=button('resetScript','rotate-ccw','Discard',{disabled:sourceDraft===model.script})+button('saveScript','check','Save draft',{css:'primary',disabled:sourceDraft===model.script})
      body=`<textarea id="source" aria-label="${t('Script')}" spellcheck="false"></textarea>`
      break
    case 'Diagnostics':
      body=model.fixed?`<span class="good">${svg('circle-check')} ${t('No open issues')}</span>`:
        button('inspectIssue','triangle-alert','Scout drone　 /　 Patrol target missing',{css:'wide warn explain',content:svg('triangle-alert')+
          '<span>Scout drone　 /　 '+t('Patrol target missing')+'</span>'+gap+wordsOnly(t('Inspect'))+svg('chevron-right')})
  }
  el.innerHTML=`<header>${glyph(panels[tray],tray)}${wordsOnly(t(tray))}${gap}${tools}${closeButton('closeTray')}</header>`+body
  if(tray==='Dialogue')doorResult()
  if(tray==='Script')$('source').value=sourceDraft
}

function openTray(next){
  closePop()
  agent=false;proposal=null;draft=false
  note()
  tray=tray===next?'':next
  draw()
}
function ask(force=false){
  closePop()
  agent=force||!agent
  tray='';pins=[...selected];proposal=null;draft=false
  note()
  draw()
}
function bubble(){
  const el=$('agent')
  if(!agent){el.replaceChildren();return}
  const summary=proposal===null?'':proposal!==revision?`<p class="warn">${t('Scene changed · Preview again')}</p>`:
    `<p>Scout drone → ${t('Follow')} Hero · ${model.stop} m</p>`+
    button('accept','check','Apply as one edit',{css:'primary explain'})
  el.innerHTML=`<header>${svg('sparkles')}${wordsOnly(t('Agent'))}${gap}<small>${t('Local study')}</small>${closeButton('agent')}</header>
    <div class="row pins">${pins.map(i=>objectButton(i,'pin','pick',true)).join('')}</div>
    <input aria-label="${t('Request')}" id="request" dir="auto">
    <div id="result">${summary}</div><div class="row"><small>${t('Click objects to pin')}</small>${gap}${button('preview','scan','Preview',{css:'on'})}</div>`
  $('request').value=promptText
}
function preview(){
  if(!pins.includes(0)||!pins.includes(1)||pins.length!==2||!/^have the drone follow the hero[.!]?$/i.test(promptText.trim())){
    $('result').textContent=t('Study supports Hero + Scout drone with “Have the drone follow the hero”.')
    return
  }
  proposal=revision
  draw()
}
function inspectIssue(){
  tray='';tool=0;agent=false;selected=[1];issue=true;tab=2;inspector=true;showPath=false
  draw()
}
function start(){
  if(proposal!==null||draft){note('Apply or discard the link preview first');return}
  closePop()
  agent=false;tray='';run='Playing';tick=0
  note(t('Transport study · Static scene'))
  draw()
}
function clean(){
  closePop()
  document.body.classList.toggle('clean')
  fit()
}
function scenario(n){
  inspector=true
  selected=[0];tool=1;tab=0;agent=false;draft=false;proposal=null;tray='';issue=false;showPath=false;run=''
  closePop()
  note()
  if(n===1)selected=[]
  if(n===2)selected=[0,1]
  if(n===3)selected=[0,3]
  if(n===4){if(model.fixed)edit(()=>model.fixed=false);inspectIssue();return}
  if(n===5){setTool(5);return}
  if(n===6){agent=true;pins=[0,1];proposal=revision-1}
  if(n===7){run='Paused';tick=88;note(t('Transport study · Static scene'))}
  if(n===8)tray='Movement'
  if(n===9)tray='Dialogue'
  draw()
}
function menu(which){
  if(popup===which){closePop();return}
  popup=which
  const p=$('popup')
  p.classList.toggle('right',which==='view'||which==='language')
  const lists={
    scene:scenarios.map((n,i)=>['scenario:'+i,['speed','mouse-pointer-2','layers','lock','triangle-alert','spline','sparkles','pause','footprints','messages-square'][i],n]),
    search:tools.map((n,i)=>['tool:'+i,toolGlyph[i],n]).concat(
      Object.entries(trays).map(([n,key])=>[n==='Agent'?'agent':'tray:'+n,key,n])),
    view:[['clean','maximize','Clean view · G'],['tree','layers','Scene tree'],['inspector','panel-right','Inspector'],['path','route','Patrol overlay'],['labels','shapes',symbolic?'Show labels':'Show symbols']],
    language:Object.entries(workbenchLanguages).map(([id,n])=>['lang:'+id,id===locale?'check':'languages',n])
  }
  const title={scene:'Rooftop · Study scenarios',search:'Find tool',view:'Viewport',language:'Language'}[which]
  p.innerHTML=`<header>${t(title)}${gap}${closeButton('closePop')}</header>`+
    (which==='search'?`<input id="find" aria-label="${t('Find tool')}" placeholder="${t('Search tools…')}">`:'')+
    lists[which].map(([id,key,n])=>button(id,key,n,{css:'entry',raw:which==='language'})).join('')
  if(which==='search')$('find').focus()
}
function fit(){
  const root=document.body.style
  root.setProperty('--dock',Math.ceil($('dock').getBoundingClientRect().height)+'px')
  const opt=$('options'), file=$('file'), view=$('view'), top=$('top')
  top.classList.remove('stacked','tight')
  if(!run&&!document.body.classList.contains('clean')){
    const collision=()=>file.getBoundingClientRect().right+7>opt.getBoundingClientRect().left ||
      opt.getBoundingClientRect().right+7>view.getBoundingClientRect().left
    if(collision())top.classList.add('tight')
    if(collision())top.classList.add('stacked')
  }
  const start=Math.round(top.getBoundingClientRect().bottom)+12
  root.setProperty('--top',start+'px')
  // Keep every tool scrollable above an open bubble. Measure each side independently
  // because the compact rail and the expanded tree take up different widths.
  const box=$('agent').getBoundingClientRect()
  for(const panel of [$('rail'),$('tree'),$('ins')]){
    const rect=panel.getBoundingClientRect()
    if(box.width && rect.right>box.left && rect.left<box.right){
      panel.style.setProperty('--above-agent',Math.max(0,Math.floor(box.top)-start-8)+'px')
    } else panel.style.removeProperty('--above-agent')
  }
}
function paintRange(el){
  el.style.setProperty('--percent',100*(el.valueAsNumber-(+el.min))/(+el.max-(+el.min))+'%')
}
function draw(){
  const focused=document.activeElement
  const anchor=focused?.dataset.action
  const field=focused?.matches('input[type=range]') ? focused.getAttribute('aria-label') : null
  const scroll=$('ins').scrollTop
  hideTip()
  if(['Movement','Dialogue'].includes(tray)&&(many()||current()!==0))tray=''
  document.documentElement.lang=locale
  for(const el of document.querySelectorAll('section[aria-label]')){
    el.dataset.nameKey??=el.getAttribute('aria-label')
    el.setAttribute('aria-label',t(el.dataset.nameKey))
  }
  document.body.classList.toggle('symbolic',symbolic)
  document.body.classList.toggle('testing',!!run)
  document.body.classList.toggle('raised',!!tray)
  document.body.classList.toggle('hasTree',tree)
  topBar()
  trees()
  inspect()
  scene()
  drawer()
  bubble()
  document.querySelectorAll('input[type=range]').forEach(paintRange)
  fit()
  $('ins').scrollTop=scroll
  if(field)document.querySelector(`input[type=range][aria-label="${CSS.escape(field)}"]`)?.focus({preventScroll:true})
  else if(anchor)document.querySelector(`button[data-action="${CSS.escape(anchor)}"]`)?.focus({preventScroll:true})
}
const actions={
  labels:togglePresentation,
  menu, closePop, scenario:i=>scenario(+i),
  lang:l=>{locale=l;draw()},
  pick:(i,e)=>pick(+i,e.shiftKey),
  tool:i=>setTool(+i),
  tray:openTray,
  closeTray:()=>openTray(tray),
  tree:()=>{tree=!tree;if(tree&&innerWidth<=680)inspector=false;draw()},
  reveal:()=>{tree=true;if(innerWidth<=680)inspector=false;draw()},
  inspector:()=>{inspector=!inspector;if(inspector&&innerWidth<=680) tree=false;draw()},
  undo:()=>historyStep(true),redo:()=>historyStep(false),
  local:()=>{local=!local;draw()},
  snap:()=>{snap=(snap+1)%4;draw()},
  play:start, pause:()=>{run=run==='Paused'?'Playing':'Paused';draw()}, step:()=>{if(run==='Paused')tick++;draw()},
  stop:()=>{run='';note();draw()},clean,
  selectAll:()=>{selected=[0,1,2,4,5];draw()},exclude:()=>{selected=selected.filter(i=>i!==3);draw()},clear:()=>pick(-1),
  tab:i=>{tab=+i;draw()},
  bind:()=>edit(()=>{model.fixed=true;issue=false}),
  applyLink:()=>edit(()=>{model.link=!model.link;draft=false;note()}),
  path:()=>{showPath=!showPath;draw()},
  issue:()=>{issue=true;tab=2;draw()},
  inspectIssue,
  locate:()=>{tray='';tool=0;pick(1)},
  asset:i=>{tray='';tool=0;pick(+i)},
  card:()=>edit(()=>model.card=!model.card),
  mute:()=>edit(()=>model.muted=!model.muted),
  prev:()=>{step=Math.max(0,step-1);draw()},next:()=>{step=Math.min(239,step+1);draw()},
  resetScript:()=>{sourceDraft=model.script;draw()},saveScript:()=>edit(()=>model.script=sourceDraft),
  ask:()=>ask(true),agent:()=>ask(),preview,
  accept:()=>{if(proposal===revision)edit(()=>{model.link=true;agent=false;proposal=null;selected=[1];tab=2;tool=0})}
}
document.addEventListener('pointerdown',e=>{
  if(popup&&!e.target.closest('#popup,#file,#view'))closePop()
  // Keep uncommitted numbers, text, carets and native undo intact across a view change.
  if(e.target.closest('#labelToggle'))e.preventDefault()
})
document.addEventListener('click',e=>{
  const btn=e.target.closest('button[data-action]')
  if(!btn){
    if(e.target.closest('#stage')){
      if(document.body.classList.contains('clean'))clean()
      else if(!run&&!agent)pick(-1)
    }
    return
  }
  if(btn.disabled)return
  if(btn.closest('#popup'))closePop()
  hideTip()
  const [key,arg]=btn.dataset.action.split(':')
  actions[key](arg,e)
})
$('plate').addEventListener('contextmenu',e=>{
  e.preventDefault()
  if(run||document.body.classList.contains('clean'))return
  const hit=e.target.closest('[data-hit]')
  if(hit)selected=[+hit.dataset.hit]
  ask(true)
})
document.addEventListener('input',e=>{
  const el=e.target
  if(el.type==='range')paintRange(el)
  switch(el.id){
    case 'request':promptText=el.value;proposal=null;scene();$('result').replaceChildren();break
    case 'find':
      for(const row of $('popup').querySelectorAll('.entry'))row.hidden=!row.textContent.toLocaleLowerCase().includes(el.value.toLocaleLowerCase())
      break
    case 'proximity':proximity=+el.value;doorResult();break
    case 'playhead':step=+el.value;$('frame').textContent=step+'f / 240f';break
    case 'source':
      sourceDraft=el.value
      for(const btn of $('tray').querySelectorAll('[data-action$=Script]'))btn.disabled=sourceDraft===model.script
      break
    default:if(el.dataset.prop&&el.type==='range')el.nextElementSibling.value=el.value
  }
})
document.addEventListener('change',e=>{
  const el=e.target, {prop,axis,object,rule}=el.dataset
  if(!prop&&!axis&&!rule)return
  const n=el.valueAsNumber
  if(!el.validity.valid||!Number.isFinite(n)){
    note('Outside the valid range')
    el.value=el.defaultValue
    return
  }
  if(rule&&((rule==='start'&&n<=model.stop)||(rule==='stop'&&n>=model.start))){
    note(t('Start distance')+' > '+t('Stop distance'))
    el.value=model[rule]
    return
  }
  note()
  if(rule)edit(()=>model[rule]=n)
  else if(axis&&!locked())edit(()=>selected.forEach(i=>model.props[i+':'+axis]=n))
  else if(prop&&(object==='material'||object==='mixer'||!locked()))edit(()=>model.props[object+':'+prop]=n)
})
document.addEventListener('keydown',e=>{
  const field=e.target.matches('input:not([type=range]),textarea,[contenteditable]')
  if(field){
    if(e.key==='Escape'){
      if(popup)closePop()
      else if(e.target.id==='source') e.target.blur()
      else {e.target.value=e.target.defaultValue;e.target.blur();draw()}
    }else if(e.key==='Enter'&&!e.target.matches('textarea')){
      if(e.target.id==='request')preview()
      else if(e.target.id==='find')$('popup').querySelector('.entry:not([hidden])')?.click()
      else e.target.blur()
    }
    return
  }
  if(e.key==='Escape'){
    if(popup)closePop()
    else if(document.body.classList.contains('clean'))clean()
    else if(run)actions.stop()
    else if(agent)ask()
    else if(tray)openTray(tray)
    else{draft=false;setTool(0)}
    return
  }
  if(!e.repeat&&!e.metaKey&&!e.ctrlKey&&!e.altKey&&!e.shiftKey&&e.key==='\\'){togglePresentation();return}
  if(run)return
  if(e.metaKey||e.ctrlKey){
    if(e.key.toLowerCase()==='k'){e.preventDefault();menu('search')}
    else if(e.key.toLowerCase()==='z'){e.preventDefault();historyStep(!e.shiftKey)}
    return
  }
  if(e.altKey||e.shiftKey||popup)return
  if(e.key==='g'){clean();return}
  if(document.body.classList.contains('clean'))return
  const i='qwerbpl'.indexOf(e.key)
  if(i>=0)setTool(i)
})
let tipTimer
function hideTip(){
  clearTimeout(tipTimer)
  $('tooltip').hidden=true
}
function describe(e){
  const target=e.target.closest('[data-tip]')
  if(!target||e.type==='focusin'&&!target.matches(':focus-visible'))return
  hideTip()
  tipTimer=setTimeout(()=>{
    if(!target.isConnected||!target.getClientRects().length)return
    const rect=target.getBoundingClientRect(), tip=$('tooltip')
    tip.textContent=target.dataset.tip
    tip.hidden=false
    const w=tip.offsetWidth,h=tip.offsetHeight
    tip.style.left=Math.max(8,Math.min(innerWidth-w-8,rect.left+(rect.width-w)/2))+'px'
    tip.style.top=(rect.bottom+h+16>innerHeight?rect.top-h-8:rect.bottom+8)+'px'
  },e.type==='focusin'?120:400)
}
for(const name of ['pointerover','focusin'])document.addEventListener(name,describe)
for(const name of ['pointerout','focusout','pointerdown','scroll'])document.addEventListener(name,hideTip,true)
window.addEventListener('resize',fit)
const resize=new ResizeObserver(fit)
for(const panel of [$('agent'),$('dock')])resize.observe(panel)
draw()
