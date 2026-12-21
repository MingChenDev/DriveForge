import csv,json,webbrowser
from pathlib import Path


def render(out:Path,metrics,frames,launch):
    def read(name):
        return json.loads((out/name).read_bytes()) if (out/name).exists() else {}
    data=[]
    for f in frames:
        data.append(dict(id=f["sample_data_token"],scene=f["scene_token"]+" / "+f["camera_id"],
            split=f["split"],url=Path(f["image_path"]).as_uri() if f["image_path"] else "",
            w=f["image_width"],h=f["image_height"],refs=f["objects"],source=f["provenance"]))
    with (out/"training_history.csv").open() as file:
        history=list(csv.DictReader(file))
    payload=[metrics,data,history,read("tracks.json"),read("answers.json"),read("ranking.json") or [],
             read("residuals.json"),(out/"config.yaml").read_text()]
    path=out/"report.html"
    path.write_text(HTML.replace("PAYLOAD",json.dumps(payload).replace("<","\\u003c")),encoding="utf8")
    if launch:
        webbrowser.open(path.resolve().as_uri())


HTML="""<!doctype html><meta charset=utf-8><title>DriveForge | Experiment</title>
<style>
body{background:#0c1621;color:#e5edf6;margin:4% auto;width:90%;max-width:1240px;font:15px system-ui}
header,section{display:flex;align-items:center;gap:16px;flex-wrap:wrap}h1{letter-spacing:-2px;margin-right:auto}
b,a,h3{color:#56dfbd}article{background:#142333;padding:20px;border:1px solid #273b4d;border-radius:12px;margin:12px 0;flex:1;min-width:270px}
button,select,input{accent-color:#56dfbd;background:#20374a;color:white;padding:8px;border:0;border-radius:5px}
canvas{width:100%;background:#09121b}pre{max-height:300px;overflow:auto;color:#b5c8da;font-size:13px}
table{width:100%;text-align:left}td,th{padding:8px;border-bottom:1px solid #284154}tr:hover{background:#253952;cursor:pointer}
</style><header><h1>DriveForge</h1><b id=badge></b><a href=metrics.json download>Export metrics</a>
<button onclick="print()">Print report</button></header><section id=stats></section>
<article><h3>Dataset explorer &nbsp; / &nbsp; Auto-GT</h3>
<select id=scene></select> <button id=play>Play</button> <input type=range min=0 value=0 id=slider>
<label><input type=checkbox id=boxes checked> Candidates</label> <label><input type=checkbox id=refs> References</label>
<canvas id=view></canvas><pre id=info></pre></article>
<section id=charts></section><article><h3>Review queue · unreviewed</h3><div style="overflow:auto;max-height:380px">
<table id=queue><tr><th>Frame</th><th>Difficulty</th><th>Residual</th><th>Disagreement</th></tr></table></div></article>
<article><h3>Experiment record</h3><pre id=record></pre></article>
<script>
const [m,F,H,T,A,R,Z,C]=PAYLOAD,$=id=>document.getElementById(id),fmt=x=>JSON.stringify(x,null,2)
$('badge').textContent=m.id+' / '+(m.synthetic?'SYNTHETIC · plumbing only':'nuScenes · projected references')
for(let [key,v] of Object.entries(m.samples)){let el=document.createElement('article');el.textContent=key+' / '+v+' frames';$('stats').append(el)}
let S=$('scene'),L=$('slider'),seq,timer,version=0
for(let s of new Set(F.map(f=>f.scene)))S.add(new Option(s,s))
function change(){seq=F.filter(f=>f.scene==S.value);L.max=seq.length-1;L.value=0;draw()}
function draw(){
let f=seq[+L.value],can=$('view'),ctx=can.getContext('2d'),v=++version
can.width=f.w;can.height=f.h
$('info').textContent=fmt({frame:f.id,split:f.split,reference:f.source,semantic:A[f.id],pseudo:T[f.id],forecast:Z[f.id]})
function overlay(){
ctx.lineWidth=Math.max(1,f.w/650);ctx.font=Math.max(8,f.w/80)+'px monospace'
for(let [on,list,color] of [[$('refs').checked,f.refs,'#ffcb69'],[$('boxes').checked,T[f.id]||[],'#56dfbd']]){
if(!on)continue
ctx.strokeStyle=ctx.fillStyle=color
for(let o of list){let [x,y,r,b]=o.bbox;ctx.strokeRect(x,y,r-x,b-y)
ctx.fillText(o.category+' '+(o.confidence?.toFixed(2)||'')+' '+(o.track_id||'').slice(-7),x,y-2)
if(o.track_id){ctx.beginPath();for(let g of seq.slice(Math.max(0,+L.value-9),+L.value+1)){
let q=T[g.id]?.find(t=>t.track_id==o.track_id)?.bbox;if(q)ctx.lineTo((q[0]+q[2])/2,q[3])}ctx.stroke()}}}}
if(!f.url)return overlay()
let im=new Image();im.onload=()=>{if(version==v){ctx.drawImage(im,0,0);overlay()}};im.src=f.url}
S.onchange=change;L.oninput=$('refs').onchange=$('boxes').onchange=draw;change()
$('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(()=>{L.value=(+L.value+1)%seq.length;draw()},500);$('play').textContent=timer?'Pause':'Play'}
for(let r of R){let tr=$('queue').insertRow();for(let v of [r.frame_id,r.score.toFixed(3),r.residual.toFixed(3),r.disagreement.join(', ')])tr.insertCell().textContent=v
tr.onclick=()=>{S.value=F.find(f=>f.id==r.frame_id).scene;change();L.value=seq.findIndex(f=>f.id==r.frame_id);draw();$('view').scrollIntoView()}}
function chart(title,series){
let el=document.createElement('article');$('charts').append(el);let h=document.createElement('h3');h.textContent=title;el.append(h)
let canvas=document.createElement('canvas');canvas.width=480;canvas.height=200;el.append(canvas)
let g=canvas.getContext('2d'),all=Object.values(series).flat().map(Number),lo=Math.min(0,...all),hi=Math.max(...all)
Object.entries(series).forEach(([k,ys],i)=>{g.strokeStyle=g.fillStyle=['#56dfbd','#ffcb69','#98adff'][i];g.lineWidth=3;g.beginPath()
ys.forEach((y,j)=>{let x=12+450*j/Math.max(1,ys.length-1),p=155-140*(y-lo)/(hi-lo||1);g.lineTo(x,p);g.fillRect(x-2,p-2,4,4)})
g.stroke();g.font='13px monospace';g.fillText(k+' '+Number(ys.at(-1)).toFixed(3),i*160+3,187)})}
for(let model of new Set(H.map(r=>r.model))){let rows=H.filter(r=>r.model==model);chart(model+' / epoch loss',{train:rows.map(r=>r.train),validation:rows.map(r=>r.validation)})}
if(m.world)chart('Forecast MSE / horizon',Object.fromEntries(['persistence','linear','transformer'].map(k=>[k,m.world[k].horizon])))
if(R.length){let z=F.filter(f=>Z[f.id]).slice(0,80).map(f=>Z[f.id]);chart('Latent coordinate 0 / first 80 targets',{observed:z.map(a=>a.observed[0]),predicted:z.map(a=>a.predicted[0])})}
if(m.tuned)for(let k of ['macro_f1','valid_json'])chart('Qwen / '+k,{base:[m.baseline[k]],tuned:[m.tuned[k]]})
$('record').textContent=C+'\\n'+fmt(m)
</script>"""
