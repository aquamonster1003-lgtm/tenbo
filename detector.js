// 牌検出モジュール。model/model.json と model/model.onnx を読み込んで動作する。
(function(){
const HON={e:27,east:27,'東':27,s:28,south:28,'南':28,w:29,west:29,'西':29,n:30,north:30,'北':30,haku:31,white:31,'白':31,hatsu:32,green:32,'發':32,'发':32,fa:32,chun:33,red:33,zhong:33,'中':33};
const SUIT={m:0,man:0,wan:0,character:0,char:0,crack:0,p:1,pin:1,tong:1,dot:1,circle:1,s:2,sou:2,tiao:2,bamboo:2,bam:2};
const has=(o,k)=>Object.prototype.hasOwnProperty.call(o,k);
// ラベル文字列 → 牌番号（0-33、赤5は 34=赤5萬 35=赤5筒 36=赤5索）。不明は -1
function mapLabel(l,map){
 if(map&&has(map,l))return map[l];
 const s=String(l).trim().toLowerCase();
 if(has(HON,s))return HON[s];
 if(has(HON,l))return HON[l];
 let m=s.match(/^(?:red|aka|r)[-_ ]?([0-9])[-_ ]?([a-z]+)$/)||s.match(/^([0-9])[-_ ]?([a-z]+?)[-_ ]?(?:r|red|aka)$/);
 const red=!!m;
 if(!m)m=s.match(/^([0-9])[-_ ]?([a-z]+)$/);
 if(!m){const q=s.match(/^([a-z]+)[-_ ]?([0-9])$/);if(q)m=[0,q[2],q[1]]}
 if(!m)return -1;
 const n=+m[1],su=m[2];
 if(su==='z'||su==='honor')return n>=1&&n<=7?27+n-1:-1;
 if(!has(SUIT,su))return -1;
 const k=SUIT[su];
 if(n===0||(red&&n===5))return 34+k;
 return n>=1?k*9+n-1:-1}
function iou(a,b){const x1=Math.max(a[0],b[0]),y1=Math.max(a[1],b[1]),x2=Math.min(a[2],b[2]),y2=Math.min(a[3],b[3]),i=Math.max(0,x2-x1)*Math.max(0,y2-y1),u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return u>0?i/u:0}
function nms(L,th){L.sort((a,b)=>b.score-a.score);const k=[];L.forEach(c=>{if(k.every(q=>iou(q.box,c.box)<th))k.push(c)});return k}
// 出力テンソル（YOLOv8系 [1,4+nc,N] / v5系 [1,N,5+nc]）を検出結果に変換
function decode(data,dims,cfg,sc){
 const nc=cfg.labels.length;let N,C,cf;
 if(dims[1]<dims[2]){C=dims[1];N=dims[2];cf=true}else{N=dims[1];C=dims[2];cf=false}
 const get=(i,c)=>cf?data[c*N+i]:data[i*C+c],v5=cfg.format==='v5',off=v5?5:4,kx=cfg.norm?sc.W:1,ky=cfg.norm?sc.H:1,out=[];
 for(let i=0;i<N;i++){let best=-1,bs=0;
  for(let c=0;c<nc&&off+c<C;c++){const q=get(i,off+c);if(q>bs){bs=q;best=c}}
  const conf=v5?bs*get(i,4):bs;if(best<0||conf<cfg.conf)continue;
  const cx=get(i,0)*kx,cy=get(i,1)*ky,w=get(i,2)*kx,h=get(i,3)*ky;
  out.push({c:best,score:conf,box:[(cx-w/2-sc.px)/sc.s+sc.ox,(cy-h/2-sc.py)/sc.s+sc.oy,(cx+w/2-sc.px)/sc.s+sc.ox,(cy+h/2-sc.py)/sc.s+sc.oy]})}
 return nms(out,cfg.iou)}
function loadScript(src){return new Promise((ok,ng)=>{const s=document.createElement('script');s.src=src;s.onload=ok;s.onerror=()=>ng(new Error(src+' を読み込めません'));document.head.appendChild(s)})}
const D={ready:false,err:'',decode,mapLabel,
async load(){
 if(D.ready)return true;
 try{
  const r=await fetch('model/model.json');if(!r.ok)throw new Error('model/model.json が見つかりません');
  const c=await r.json();
  if(!Array.isArray(c.labels)||!c.labels.length)throw new Error('model.json に labels がありません');
  D.cfg=Object.assign({size:640,conf:0.45,iou:0.5,format:'v8',file:'model.onnx'},c);
  D.ids=D.cfg.labels.map(l=>mapLabel(l,D.cfg.map));
  const mr=await fetch('model/'+D.cfg.file);if(!mr.ok)throw new Error('model/'+D.cfg.file+' が見つかりません');
  const mb=new Uint8Array(await mr.arrayBuffer());
  await loadScript('ort/ort.wasm.min.js');
  ort.env.wasm.wasmPaths=new URL('ort/',location.href).href;ort.env.wasm.numThreads=1;
  D.sess=await ort.InferenceSession.create(mb,{executionProviders:['wasm']});
  const z=D.cfg.size;D.W=Array.isArray(z)?z[1]:z;D.H=Array.isArray(z)?z[0]:z;D.cv=document.createElement('canvas');D.cv.width=D.W;D.cv.height=D.H;D.cx=D.cv.getContext('2d',{willReadFrequently:true});D.buf=new Float32Array(3*D.W*D.H);
  D.ready=true;return true
 }catch(e){D.err=e&&e.message?e.message:String(e);return false}},
async detect(v,crop){
 const W=D.W,H=D.H,c=crop||{x:0,y:0,w:v.videoWidth,h:v.videoHeight},s=Math.min(W/c.w,H/c.h),nw=Math.round(c.w*s),nh=Math.round(c.h*s),px=Math.floor((W-nw)/2),py=Math.floor((H-nh)/2),cx=D.cx;
 cx.fillStyle='rgb(114,114,114)';cx.fillRect(0,0,W,H);cx.drawImage(v,c.x,c.y,c.w,c.h,px,py,nw,nh);
 const d=cx.getImageData(0,0,W,H).data,A=W*H,f=D.buf;
 for(let i=0,j=0;i<A;i++,j+=4){f[i]=d[j]/255;f[A+i]=d[j+1]/255;f[2*A+i]=d[j+2]/255}
 const r=await D.sess.run({[D.sess.inputNames[0]]:new ort.Tensor('float32',f,[1,3,H,W])}),o=r[D.sess.outputNames[0]];
 const res=[];decode(o.data,o.dims,D.cfg,{s,px,py,ox:c.x,oy:c.y,W,H}).forEach(b=>{const id=D.ids[b.c];if(id>=0)res.push({id,label:D.cfg.labels[b.c],score:b.score,box:b.box})});
 return res}};
window.TileDetector=D})();
