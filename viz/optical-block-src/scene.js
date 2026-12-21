import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const $ = id => document.getElementById(id);
const layers = [
 {short:'Master laser',title:'01 / Master laser',status:'Coherent carrier · shared source',description:'In this VCSEL concept, master light enters the emitters as an optical seed via the fan-out. A separate master tap bypasses encoding and the glass to supply the homodyne reference. Open Laser → input to follow both connections.',specs:[['Source','Single wavelength · low phase noise'],['Role here','Optical seed + output reference'],['Model wavelength','940 nm repository default'],['Data control','Independent electronic driver per channel']]},
 {short:'CMOS + VCSELs',title:'02 / CMOS driver + VCSEL array',status:'Encoding concept · array integration open',description:'Each VCSEL receives two inputs: injected master light and an electrical drive from CMOS. The current controls emission, while optical injection establishes locking within a finite operating range. This concept uses directly modulated lasers as the encoding devices.',specs:[['Channels','4,096 · 64 × 64'],['Two physical inputs','Optical seed + electrical current'],['Open hardware work','Locking, phase and amplitude calibration'],['Signed input','Needs phase / sign encoding beyond brightness']]},
 {short:'Leader fan-out',title:'03 / Leader fan-out',status:'Diffractive splitter · coherent locking open',description:'The master feed reaches this diffractive splitter from the side. Teal seed light travels down to the VCSELs; encoded amber light returns upward through the same transmissive layer.',specs:[['Function','Injection-lock the emitter array'],['Propagation','Seed ↓ · encoded signal ↑'],['Optic','Transmissive fan-out; not a mirror'],['Integration target','Stable phase across 4,096 channels']]},
 {short:'Glass plates',title:'04 / Glass weight plates',status:'Passive optics · compilation open',description:'Three phase plates are shown. Their fixed relief patterns encode one trained matrix; propagation mixes the input field between plates. The blue texture represents etch levels.',specs:[['Operation','y = W · x'],['Storage','Fixed etched phase relief'],['Brief target','0.47 µm pixels · 8–16 levels'],['Current repo default','3.76 µm pitch @ 940 nm']]},
 {short:'Reference mix',title:'05 / Reference mix',status:'Homodyne function · phase stability required',description:'A second tap of the same master source mixes with the output signal immediately before detection. The reference establishes a phase against which the field can be read with sign.',specs:[['Inputs','Matrix output + master reference'],['Readout','Phase-referenced / balanced homodyne'],['Reference path','Separate teal branch'],['Constraint','Reference phase and detector balance']]},
 {short:'Detector array',title:'06 / Detector array + readout',status:'Electrical boundary · vector readout',description:'The output field is measured against the reference and returned to electronics. Attention, KV state, nonlinearities and normalization remain electronic; the next block receives a newly encoded vector.',specs:[['Output','Activation vector · not final text'],['Boundary','Optical → electrical → next input'],['Electronic work','Attention · KV · norms · nonlinearities'],['Sampling','After the final model layer']]}
];
const views=['block','pipeline','input','evidence'];
let selected=3, selectVisual=()=>{}, currentView='block', sceneReady=false;
const strip=$('layer-strip'), labelHost=$('scene-labels');
layers.forEach((layer,i)=>{
 const b=document.createElement('button'); b.innerHTML='<span class="num">'+String(i+1).padStart(2,'0')+'</span>'+layer.short; b.setAttribute('aria-pressed',String(i===selected));b.onclick=()=>selectLayer(i);strip.appendChild(b);
 const label=document.createElement('button');label.className='scene-label';label.innerHTML='<b>'+String(i+1).padStart(2,'0')+'</b>'+layer.short;label.setAttribute('aria-pressed',String(i===selected));label.onclick=()=>selectLayer(i);labelHost.appendChild(label);
});
function selectLayer(i){
 selected=i; const layer=layers[i];$('detail-title').textContent=layer.title;$('detail-status').textContent=layer.status;$('detail-description').textContent=layer.description;
 $('detail-specs').replaceChildren(...layer.specs.map(([k,v])=>{const box=document.createElement('div'),dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;box.append(dt,dd);return box;}));
 [...strip.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));[...labelHost.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));selectVisual(i);
}
function setView(view){
 if(!views.includes(view))view='block';
 currentView=view;views.forEach(id=>{const on=id===view;$(id).hidden=!on;$('tab-'+id).setAttribute('aria-selected',String(on));$('tab-'+id).tabIndex=on?0:-1;});
 try{history.replaceState(null,'','#'+view);}catch{}
 if(view==='block')window.dispatchEvent(new Event('resize'));
}
views.forEach(id=>{$('tab-'+id).onclick=()=>setView(id);$('tab-'+id).onkeydown=e=>{if(['ArrowRight','ArrowLeft','Home','End'].includes(e.key)){e.preventDefault();const step=e.key==='ArrowLeft'?-1:1;const next=e.key==='Home'?views[0]:e.key==='End'?views.at(-1):views[(views.indexOf(currentView)+step+views.length)%views.length];setView(next);$('tab-'+next).focus();}};});
$('show-input').onclick=()=>{setView('input');$('tab-input').focus();};
setView(location.hash.slice(1));
window.addEventListener('hashchange',()=>setView(location.hash.slice(1)));

function setupInputExplorer(){
 const routes={
  vcsel:{device:'VCSEL cavity',role:'seed in · driven emission out',port:'drive current Iⱼ',description:"Seed light enters each VCSEL's laser cavity. Within its locking range, the emitter follows the master's frequency with a controlled phase relationship. Its electrical pump supplies optical gain; the per-channel current writes the data.",constraint:'Current modulation can also move the phase and locking operating point. A large array needs calibrated amplitude and phase, not only 16 repeatable brightness settings.',position:'In the current 3D concept: CMOS driver under the VCSEL die → transmissive fan-out above it → glass plates. Seed light travels down from the fan-out; encoded emission travels up through it.'},
  modulator:{device:'EO encoder',role:'carrier in · shaped field out',port:'drive voltage Vⱼ',description:'The master beam is split or spread across the encoding channels. Each modulator receives that light and an independently controlled electrical signal. The signal changes the optical material\'s refractive index; phase control and interference or polarization optics can set the output amplitude.',constraint:'The modulator reshapes the supplied optical field. Loss, voltage range, bias drift and phase accuracy belong in the hardware budget. An amplitude / sign encoder may require more than one optical element per logical input.',position:'Alternative front end: master laser → beam expansion / fan-out → electrically addressed modulator array → glass plates. The drivers connect to the modulators. There is no injection-lock fan-out or VCSEL gain stage in this route; the current 3D model continues to show the VCSEL concept.'}
 };
 function route(mode){
  const r=routes[mode];['vcsel','modulator'].forEach(k=>$('route-'+k).setAttribute('aria-pressed',String(k===mode)));
  $('encoding-device').textContent=r.device;$('encoding-role').textContent=r.role;$('electrical-port').textContent=r.port;$('route-description').textContent=r.description;$('route-constraint').textContent=r.constraint;$('input-position').textContent=r.position;
 }
 $('route-vcsel').onclick=()=>route('vcsel');$('route-modulator').onclick=()=>route('modulator');
 function wave(amplitude,mid){return Array.from({length:185},(_,i)=>{const x=20+i*2,y=mid-Math.sin(i/184*Math.PI*12)*amplitude;return(i?'L':'M')+x.toFixed(2)+' '+y.toFixed(2);}).join(' ');}
 $('master-wave').setAttribute('d',wave(25,62));
 function activation(){const code=Number($('activation-code').value),a=code/15;$('activation-code-value').textContent=code+' / 15';$('field-value').textContent=a.toFixed(3);$('power-value').textContent=(a*a).toFixed(3);$('channel-wave').setAttribute('d',wave(25*a,143));$('channel-output-wire').style.opacity=.12+.88*a;}
 $('activation-code').oninput=activation;activation();route('vcsel');
}
setupInputExplorer();
let lightTheme=false,applySceneTheme=()=>{};
try{lightTheme=localStorage.getItem('light-block-theme')==='light';}catch{}
function setTheme(){
 document.documentElement.dataset.theme=lightTheme?'light':'dark';$('theme').textContent=lightTheme?'Dark theme':'Light theme';$('theme').setAttribute('aria-label','Switch to '+(lightTheme?'dark':'light')+' theme');document.querySelector('meta[name=theme-color]').content=lightTheme?'#f1f2ed':'#101719';applySceneTheme();
 try{localStorage.setItem('light-block-theme',lightTheme?'light':'dark');}catch{}
}
$('theme').onclick=()=>{lightTheme=!lightTheme;setTheme();};setTheme();
selectLayer(selected);

function initialize(){
 const host=$('canvas-host'),viewport=$('viewport');
 const scene=new THREE.Scene();
 const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true,powerPreference:'high-performance'});
 renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.6));renderer.setClearColor(0,0);
 renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.2;
 renderer.domElement.setAttribute('aria-label','Exploded optical matrix block');renderer.domElement.setAttribute('role','img');host.appendChild(renderer.domElement);
 const camera=new THREE.PerspectiveCamera(40,1,.1,150);
 const controls=new OrbitControls(camera,renderer.domElement);
 controls.enableDamping=true;controls.dampingFactor=.085;controls.minDistance=7;controls.maxDistance=42;controls.maxPolarAngle=Math.PI*.94;controls.autoRotateSpeed=.65;controls.enablePan=true;
 controls.touches.ONE=THREE.TOUCH.ROTATE;controls.touches.TWO=THREE.TOUCH.DOLLY_PAN;
 scene.add(new THREE.AmbientLight(0xd3e8ed,1.35));
 const key=new THREE.DirectionalLight(0xe5f4ff,3.2);key.position.set(7,15,10);scene.add(key);
 const fill=new THREE.DirectionalLight(0x70b8ff,2.0);fill.position.set(-8,6,-4);scene.add(fill);
 const warm=new THREE.DirectionalLight(0xffbe68,.8);warm.position.set(3,-3,5);scene.add(warm);
 const grid=new THREE.GridHelper(16,32,0x365052,0x243436);grid.position.y=-1.2;grid.material.transparent=true;grid.material.opacity=.28;scene.add(grid);
 const teal=0x62e8d1, amber=0xffb355, blue=0x69a8ff;
 const groups=[],pickables=[],outlines=[];
 const hardware=new THREE.Group(),data=new THREE.Group(),master=new THREE.Group();scene.add(hardware,data,master);
 const matrix=new THREE.Matrix4(),dummy=new THREE.Object3D(),color=new THREE.Color();
 const shaderMaterials=[];
 function group(y,id){const g=new THREE.Group();g.userData.rawY=y;g.userData.layer=id;groups.push(g);hardware.add(g);return g;}
 function mesh(g,geo,material,pos=[0,0,0],pick=true){const o=new THREE.Mesh(geo,material);o.position.set(...pos);g.add(o);if(pick){o.userData.layer=g.userData.layer;pickables.push(o);}return o;}
 function standard(c,metalness=.3,roughness=.4){return new THREE.MeshStandardMaterial({color:c,metalness,roughness});}
 function box(g,w,h,d,c,pos=[0,0,0]){return mesh(g,new THREE.BoxGeometry(w,h,d),standard(c),pos);}
 function outline(g,w,h,d,c,pos=[0,0,0]){const o=new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(w,h,d)),new THREE.LineBasicMaterial({color:c,transparent:true,opacity:.75}));o.position.set(...pos);g.add(o);outlines.push({o,id:g.userData.layer,c});return o;}
 function path(parent,points,c,r=.021,opacity=1){
  const curve=new THREE.CatmullRomCurve3(points.map(p=>new THREE.Vector3(...p)),false,'catmullrom',.05);
  const m=new THREE.MeshBasicMaterial({color:c,transparent:opacity<1,opacity,depthWrite:opacity===1});const o=new THREE.Mesh(new THREE.TubeGeometry(curve,Math.max(12,points.length*7),r,6,false),m);parent.add(o);return o;
 }
 function pins(g,y,w=5.3){
  const count=12,geo=new THREE.BoxGeometry(.12,.07,.25),mat=standard(0xadc2b2,.8,.3),inst=new THREE.InstancedMesh(geo,mat,count*4);
  for(let k=0;k<count*4;k++){const side=Math.floor(k/count),v=((k%count)/(count-1)-.5)*4.6;dummy.position.set(side<2?v:(side===2?-w/2:w/2),y,side<2?(side===0?-w/2:w/2):v);dummy.rotation.set(0,side<2?0:Math.PI/2,0);dummy.scale.set(1,1,1);dummy.updateMatrix();inst.setMatrixAt(k,dummy.matrix);}g.add(inst);
 }
 // Master laser housing and aperture.
 const laser=group(-.35,0);
 box(laser,2.05,.47,1.28,0x293b3e);box(laser,1.8,.05,1.02,0x41595c,[0,.27,0]);
 mesh(laser,new THREE.CylinderGeometry(.21,.21,.12,32),new THREE.MeshBasicMaterial({color:teal}),[0,.33,0]);
 mesh(laser,new THREE.TorusGeometry(.31,.035,8,40),standard(0x8db5b3),[0,.32,0]).rotation.x=Math.PI/2;
 outline(laser,2.05,.47,1.28,0x5b8e8c);
 // Driver PCB and a distinct bonded VCSEL die.
 const emit=group(.9,1);
 box(emit,5.35,.22,5.35,0x253b35);outline(emit,5.35,.22,5.35,0x5b8174);pins(emit,-.06,5.5);
 box(emit,4.8,.15,4.8,0x141b22,[0,.19,0]);outline(emit,4.8,.15,4.8,0x737f8c,[0,.19,0]);
 const emitterMat=new THREE.MeshBasicMaterial({color:0xffffff,toneMapped:false});
 const emitters=new THREE.InstancedMesh(new THREE.CircleGeometry(.025,6),emitterMat,4096);emitters.userData.layer=1;pickables.push(emitters);
 const values=new Uint8Array(4096),xy=[];
 for(let i=0;i<4096;i++){
  const x=(i%64-31.5)*.07,z=(Math.floor(i/64)-31.5)*.07;xy.push([x,z]);dummy.position.set(x,.278,z);dummy.rotation.set(-Math.PI/2,0,0);dummy.scale.set(1,1,1);dummy.updateMatrix();emitters.setMatrixAt(i,dummy.matrix);values[i]=Math.floor(Math.random()*16);
  color.setRGB(.11,.05,.01);emitters.setColorAt(i,color);
 }emitters.instanceMatrix.setUsage(THREE.StaticDrawUsage);emitters.instanceColor.setUsage(THREE.DynamicDrawUsage);emit.add(emitters);
 // Fine conductive traces at the edge of the die.
 const traceMat=new THREE.LineBasicMaterial({color:0x809b75,transparent:true,opacity:.55});
 const tracePoints=[];for(let i=0;i<16;i++){const p=-2.2+i*.295;tracePoints.push(p,.14,2.43,p,.14,2.64,-2.43,.14,p,-2.64,.14,p);}
 const traceGeo=new THREE.BufferGeometry().setAttribute('position',new THREE.Float32BufferAttribute(tracePoints,3));emit.add(new THREE.LineSegments(traceGeo,traceMat));
 // Transmissive fan-out splitter.
 const fan=group(2.5,2);
 const fanMat=new THREE.MeshPhysicalMaterial({color:0x5bd1bf,metalness:.18,roughness:.25,transparent:true,opacity:.19,depthWrite:false,side:THREE.DoubleSide});
 mesh(fan,new THREE.BoxGeometry(5.05,.085,5.05),fanMat);outline(fan,5.05,.085,5.05,teal);
 const seedGeo=new THREE.BufferGeometry(),seedPoints=[];
 for(let ix=0;ix<7;ix++)for(let iz=0;iz<7;iz++){seedPoints.push(-2.8,2.5,0,(ix-3)*.65,1.2,(iz-3)*.65);}
 seedGeo.setAttribute('position',new THREE.Float32BufferAttribute(seedPoints,3));master.add(new THREE.LineSegments(seedGeo,new THREE.LineBasicMaterial({color:teal,transparent:true,opacity:.12,depthWrite:false})));
 // Etch relief: representative 16-level blue masks, generated entirely in this file.
 function phaseTexture(seed){
  const n=128,arr=new Uint8Array(n*n*4);let state=seed;
  const rand=()=>{state=(Math.imul(1664525,state)+1013904223)>>>0;return state/4294967296;};
  const cells=Array.from({length:32*32},()=>Math.floor(rand()*16));
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){const cell=cells[Math.floor(y/4)*32+Math.floor(x/4)],edge=x%4===0||y%4===0,k=(y*n+x)*4;arr[k]=edge?39:40+cell*3;arr[k+1]=edge?82:95+cell*5;arr[k+2]=edge?120:155+cell*5;arr[k+3]=255;}
  const tex=new THREE.DataTexture(arr,n,n,THREE.RGBAFormat);tex.colorSpace=THREE.SRGBColorSpace;tex.magFilter=THREE.NearestFilter;tex.needsUpdate=true;return tex;
 }
 const plateY=[4.0,5.35,6.7];
 plateY.forEach((y,i)=>{
  const plate=group(y,3);const mat=new THREE.MeshPhysicalMaterial({color:blue,metalness:.14,roughness:.2,transparent:true,opacity:.3,depthWrite:false,side:THREE.DoubleSide});
  mesh(plate,new THREE.BoxGeometry(5,.12,5),mat);outline(plate,5,.12,5,0x83b9ff);
  const relief=new THREE.MeshBasicMaterial({map:phaseTexture(940+i*1453),transparent:true,opacity:.48,side:THREE.DoubleSide,depthWrite:false});
  const face=mesh(plate,new THREE.PlaneGeometry(4.64,4.64),relief,[0,.066,0]);face.rotation.x=-Math.PI/2;
  // Registration marks in all four corners.
  for(const x of [-2.36,2.36])for(const z of [-2.36,2.36])mesh(plate,new THREE.CylinderGeometry(.045,.045,.14,10),standard(0xb8d8ff),[x,0,z]);
 });
 // Reference mix plane; the signal continues upward to a separate detector plane.
 const mix=group(8.0,4);
 mesh(mix,new THREE.BoxGeometry(5.05,.065,5.05),new THREE.MeshPhysicalMaterial({color:teal,roughness:.2,metalness:.2,transparent:true,opacity:.13,depthWrite:false,side:THREE.DoubleSide}));outline(mix,5.05,.065,5.05,teal);
 const refHatch=[];for(let i=0;i<13;i++){const v=-2.3+i*.38;refHatch.push(v,.04,-2.3,v,.04,2.3);}
 mix.add(new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position',new THREE.Float32BufferAttribute(refHatch,3)),new THREE.LineBasicMaterial({color:teal,transparent:true,opacity:.25})));
 const detector=group(9.1,5);
 box(detector,5.35,.23,5.35,0x263842);outline(detector,5.35,.23,5.35,0x90b7d6);pins(detector,.05,5.5);
 box(detector,4.86,.08,4.86,0x13272d,[0,-.16,0]);
 const sensorGeo=new THREE.PlaneGeometry(.052,.052),sensors=new THREE.InstancedMesh(sensorGeo,new THREE.MeshBasicMaterial({color:0x8ed4d0,side:THREE.DoubleSide}),4096);
 for(let i=0;i<4096;i++){const [x,z]=xy[i];dummy.position.set(x,-.208,z);dummy.rotation.set(Math.PI/2,0,0);dummy.scale.set(1,1,1);dummy.updateMatrix();sensors.setMatrixAt(i,dummy.matrix);color.setRGB(.09+(i%7)*.026,.3+(i%11)*.025,.31+(i%9)*.025);sensors.setColorAt(i,color);}sensors.userData.layer=5;pickables.push(sensors);detector.add(sensors);
 box(detector,1.25,.15,1.25,0x23303b,[0,.2,0]);outline(detector,1.25,.15,1.25,0x869da7,[0,.2,0]);
 // Teal master trunk and two taps; the reference bypasses the weight plates.
 path(master,[[0,0,0],[-.7,.18,0],[-3.3,.18,0],[-3.45,1.5,0],[-3.45,8.0,0],[-2.55,8.0,0]],teal,.026);
 path(master,[[-3.45,2.5,0],[-2.7,2.5,0],[0,2.5,0]],teal,.018,.6);
 path(master,[[-2.55,8.0,0],[0,8.0,0],[2.35,8.0,0]],teal,.018,.5);
 const branchDots=new THREE.MeshBasicMaterial({color:teal});
 [2.5,8].forEach(y=>{const dot=new THREE.Mesh(new THREE.SphereGeometry(.075,12,8),branchDots);dot.position.set(-3.45,y,0);master.add(dot);});
 // Selected emitter cones, rather than an opaque cone for all 4,096 channels.
 const coneMat=new THREE.MeshBasicMaterial({color:amber,transparent:true,opacity:.032,side:THREE.DoubleSide,depthWrite:false,blending:THREE.AdditiveBlending});
 for(let ix=0;ix<4;ix++)for(let iz=0;iz<4;iz++){
  const height=2.82,o=new THREE.Mesh(new THREE.CylinderGeometry(.85,.025,height,16,1,true),coneMat);o.position.set((ix-1.5)*1.16,1.18+height/2,(iz-1.5)*1.16);data.add(o);
 }
 // Broad transmitted field volumes between the phase plates.
 for(let i=0;i<plateY.length;i++){
  const from=plateY[i]+.07,to=i<2?plateY[i+1]-.07:9.0;
  const o=new THREE.Mesh(new THREE.CylinderGeometry(2.45,2.0,to-from,28,1,true),new THREE.MeshBasicMaterial({color:amber,transparent:true,opacity:.023,side:THREE.DoubleSide,depthWrite:false,blending:THREE.AdditiveBlending}));o.position.y=(from+to)/2;data.add(o);
 }
 // A small set of drawn propagation paths makes inter-plate mixing visible.
 for(let i=0;i<20;i++){
  const a=i*2.3999,r=.35+(i%5)*.38,x=Math.cos(a)*r,z=Math.sin(a)*r;
  const points=[[x,1.2,z],[x*1.05,2.5,z*1.05],[Math.sin(a+1)*2.1,4,Math.cos(a+1)*2.1],[Math.sin(a+2.4)*2.1,5.35,Math.cos(a+2.4)*2.1],[Math.sin(a+4)*2.05,6.7,Math.cos(a+4)*2.05],[Math.sin(a+4.7)*1.95,9.0,Math.cos(a+4.7)*1.95]];
  path(data,points,amber,.007,.1);
 }
 const particleCount=100,particlePositions=new Float32Array(particleCount*3),particleGeo=new THREE.BufferGeometry();
 particleGeo.setAttribute('position',new THREE.BufferAttribute(particlePositions,3));
 const particles=new THREE.Points(particleGeo,new THREE.PointsMaterial({color:amber,size:.055,transparent:true,opacity:.8,depthWrite:false,blending:THREE.AdditiveBlending}));data.add(particles);
 let spacing=1,paused=window.matchMedia('(prefers-reduced-motion: reduce)').matches,preset='iso',transition=null,clock=0,prior=0,lastFlicker=-1;
 const vectors={iso:new THREE.Vector3(11,7,15),front:new THREE.Vector3(0,2,19),top:new THREE.Vector3(0,20,.001)};
 function target(){return new THREE.Vector3(0,4.4*spacing,0);}
 function pose(which){
  const aspect=camera.aspect,height=11.5*spacing,width=8.9;
  const distance=Math.max(height,width/Math.max(aspect,.35))/(2*Math.tan(THREE.MathUtils.degToRad(camera.fov/2)))*1.06;
  return vectors[which].clone().normalize().multiplyScalar(distance).add(target());
 }
 function fit(which,animate=true){
  preset=which;['iso','front','top'].forEach(k=>$('cam-'+k).setAttribute('aria-pressed',String(k===which)));
  const to=pose(which);if(animate)transition={from:camera.position.clone(),to,fromTarget:controls.target.clone(),toTarget:target(),start:performance.now()};else{transition=null;camera.position.copy(to);controls.target.copy(target());controls.update();}
 }
 function resize(){
  const w=host.clientWidth,h=host.clientHeight;if(!w||!h)return;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);fit(preset,false);
 }
 const observer=new ResizeObserver(resize);observer.observe(host);
 ['iso','front','top'].forEach(k=>$('cam-'+k).onclick=()=>fit(k));
 controls.addEventListener('start',()=>{transition=null;['iso','front','top'].forEach(k=>$('cam-'+k).setAttribute('aria-pressed','false'));});
 $('spacing').oninput=e=>{
  spacing=Number(e.target.value);groups.forEach(g=>g.position.y=g.userData.rawY*spacing);master.scale.y=data.scale.y=spacing;grid.position.y=-1.2*spacing;fit(preset,false);
 };
 groups.forEach(g=>g.position.y=g.userData.rawY);
 $('labels').onchange=e=>labelHost.hidden=!e.target.checked;
 $('data-light').onchange=e=>data.visible=e.target.checked;
 $('auto-rotate').onchange=e=>controls.autoRotate=e.target.checked;
 function pausedUI(){$('pause').textContent=paused?'Play':'Pause';$('pause').setAttribute('aria-pressed',String(paused));}
 $('pause').onclick=()=>{paused=!paused;pausedUI();};pausedUI();
 selectVisual=i=>{outlines.forEach(({o,id,c})=>{o.material.color.set(id===i?0xf4ead1:c);o.material.opacity=id===i?1:.6;});};
 selectVisual(selected);
 const raycaster=new THREE.Raycaster(),pointer=new THREE.Vector2();let down=null;
 renderer.domElement.addEventListener('pointerdown',e=>{down={x:e.clientX,y:e.clientY,time:performance.now()};});
 renderer.domElement.addEventListener('pointerup',e=>{
  if(!down||Math.hypot(e.clientX-down.x,e.clientY-down.y)>7||performance.now()-down.time>550)return;down=null;
  const r=renderer.domElement.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);raycaster.setFromCamera(pointer,camera);
  const hit=raycaster.intersectObjects(pickables,false)[0];if(hit)selectLayer(hit.object.userData.layer);
 });
 renderer.domElement.addEventListener('webglcontextlost',e=>{e.preventDefault();$('loading').hidden=false;$('loading').textContent='3D context interrupted. Reload to restore, or use Signal pipeline.';});
 applySceneTheme=()=>{grid.material.color.set(lightTheme?0x53736e:0x446162);grid.material.opacity=lightTheme?.26:.28;renderer.toneMappingExposure=lightTheme?1.05:1.2;coneMat.opacity=lightTheme?.085:.032;};
 applySceneTheme();resize();$('loading').hidden=true;sceneReady=true;
 const anchors=[new THREE.Vector3(1.1,-.35,0),new THREE.Vector3(2.65,.9,0),new THREE.Vector3(2.55,2.5,0),new THREE.Vector3(2.55,5.35,0),new THREE.Vector3(2.55,8,0),new THREE.Vector3(2.65,9.1,0)];
 function positionLabels(){
  if(labelHost.hidden)return;const w=host.clientWidth,h=host.clientHeight,isSmall=w<550;
  const positions=anchors.map((p,i)=>{const q=p.clone();q.y*=spacing;q.project(camera);return {i,x:(q.x*.5+.5)*w,y:(-.5*q.y+.5)*h,behind:q.z>1};}).sort((a,b)=>a.y-b.y);
  const gap=isSmall?32:37;let prev=53;
  positions.forEach(p=>{p.y=Math.max(53,Math.min(h-50,p.y),prev);prev=p.y+gap;});
  const overflow=positions[positions.length-1].y-(h-48);if(overflow>0)positions.forEach(p=>p.y-=overflow);
  positions.forEach(p=>{const el=labelHost.children[p.i],lw=el.offsetWidth||130;el.style.left=Math.max(8,Math.min(w-lw-10,p.x+12))+'px';el.style.top=p.y+'px';el.style.visibility=p.behind?'hidden':'visible';});
 }
 function flicker(){
  for(let i=0;i<4096;i++){if(Math.random()<.45)values[i]=Math.floor(Math.random()*16);const v=values[i]/15;color.setRGB(.04+v*.96,.018+v*.39,.004+v*.08);emitters.setColorAt(i,color);}
  emitters.instanceColor.needsUpdate=true;
 }
 flicker();
 function tick(now){
  requestAnimationFrame(tick);if(now-prior<32)return;const dt=Math.min((now-prior)/1000,.05);prior=now;
  if(document.hidden||currentView!=='block')return;
  if(!paused){clock+=dt;if(clock-lastFlicker>.12){flicker();lastFlicker=clock;}
   for(let i=0;i<particleCount;i++){const u=(clock*.28+i/particleCount)%1,a=i*2.3999+u*1.3,r=.15+(i%13)/13*2.0;particlePositions[i*3]=Math.cos(a)*r;particlePositions[i*3+1]=1.2+u*7.77;particlePositions[i*3+2]=Math.sin(a)*r;}
   particleGeo.attributes.position.needsUpdate=true;
  }
  if(transition){const u=Math.min(1,(now-transition.start)/500),t=u*u*(3-2*u);camera.position.lerpVectors(transition.from,transition.to,t);controls.target.lerpVectors(transition.fromTarget,transition.toTarget,t);if(u===1)transition=null;}
  controls.update(dt);renderer.render(scene,camera);positionLabels();
 }
 requestAnimationFrame(tick);
 window.addEventListener('resize',resize);
}
try{initialize();}catch(error){
 console.error('Optical block initialization failed',error);$('loading').hidden=false;$('loading').textContent='3D needs WebGL 2. The Signal pipeline view is available.';['cam-iso','cam-front','cam-top','spacing','labels','data-light','auto-rotate','pause'].forEach(id=>$(id).disabled=true);
}

