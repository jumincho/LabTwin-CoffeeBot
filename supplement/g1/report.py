"""Generate the offline Korean experiment viewer and a sidecar subtitle file."""
import json,numpy as np
from pathlib import Path
base=Path(__file__).resolve().parent
d=np.load(base/'recipe.npz')
w=np.load(base/'recipe_ik_drink.npz')['wave']
raw=np.load(base/'recipe_drink.npz')['wave']
stage=[
(0,'기존 컵 정리','남아 있던 갈색 컵을 꺼내 왼쪽에 둡니다.','00:11'),
(6.3,'물받이 컵 배치','파란색 컵을 두 노즐 아래에 맞춥니다.','00:14'),
(10.7,'전원 켜기','오른쪽 아래 전원 버튼을 누르고 손을 뗍니다.','00:19'),
(13.4,'원두 확인','원두통 덮개를 들어 올려 확인한 뒤 닫습니다.','00:23'),
(17.78,'자동 세척','전원을 켠 뒤 나오는 물은 파란색 컵에 받습니다.','00:49'),
(19.15,'새 컵 준비','세척하는 동안 초록색 컵을 오른쪽에 준비합니다.','00:35'),
(22.5,'세척수 분리','물이 담긴 파란색 컵을 왼쪽으로 옮깁니다.','01:05'),
(27,'추출용 컵 배치','초록색 컵을 노즐 아래에 놓습니다.','01:10'),
(31.8,'두 잔 옵션','파란색 ×2 버튼을 누릅니다.','01:12'),
(34,'강도 조절','원두 표시 버튼으로 강도를 한 칸에서 두 칸으로 바꿉니다.','01:13'),
(35.96,'에스프레소 선택','윗줄의 주황색 에스프레소 버튼을 누릅니다.','01:14'),
(37.98,'커피 추출','두 노즐에서 커피가 나오고 컵의 수위가 올라갑니다.','01:45'),
(41.35,'손잡이 잡기','오른손을 손잡이에 맞추고 컵을 꺼냅니다.','02:00'),
(45.6,'두 발로 운반','사전 학습된 G1 보행 정책으로 연구실 통로를 지나갑니다.','02:02'),
(68.8,'책상으로 접근','마지막 경유지를 지나 지정한 좌석 앞으로 접근합니다.','02:14'),
(73.2,'책상 앞 도착','컵을 쥔 채 목표 반경 안에서 멈춥니다.','02:20')]
def stamp(s):
    m,r=divmod(round(s*1000),60000)
    return '00:%02d:%02d,%03d'%(m,r//1000,r%1000)
(base/'G1_delivery.srt').write_text('\n\n'.join(f'{i+1}\n{stamp(t)} --> {stamp(stage[i+1][0] if i+1<len(stage) else len(w)/50)}\n{desc}' for i,(t,title,desc,orig) in enumerate(stage)),encoding='utf-8-sig')
telemetry=np.c_[d['extras'][:,0],d['drinks'][:,1],d['switch']*1000,w[:,3],raw[:,3],np.linalg.norm(w[:,1:3],axis=1)*1000,d['poses'][:,0,:2]]
page="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>G1 · 연구실 에스프레소</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:3vw;max-width:1480px;background:#f5f4ef;color:#172f2d;font:16px/1.6 'Malgun Gothic',sans-serif;word-break:keep-all}small,b,button,output{font-variant-numeric:tabular-nums}small{font-weight:bold;color:#006957;letter-spacing:.04em}h1{font-size:clamp(28px,4vw,52px);letter-spacing:-.065em;line-height:1.2;margin:.24em 0 .55em}header,section,.metric{display:flex;justify-content:space-between;align-items:center;gap:12px}section{align-items:stretch;gap:20px}article{flex:3;min-width:0}aside{flex:1;min-width:288px;padding:20px;background:white;border-radius:17px}video{width:100%;border-radius:15px 15px 0 0;display:block;background:#182d2a}#sub{background:#123d38;color:white;font-size:17px;padding:16px 20px;border-radius:0 0 15px 15px}#sub b{color:#9cedc9;margin-right:15px}h2{font-size:20px;letter-spacing:-.05em;margin:8px 0 10px}nav{display:flex;flex-wrap:wrap;gap:7px;margin:15px 0}button{border:1px solid #ccd9d2;background:white;border-radius:8px;cursor:pointer;padding:9px;color:#173b37}button.on,button:hover{background:#056954;color:white}.metric{border-bottom:1px solid #e4e9e7;font-size:14px;padding:6px 0}output{font-weight:bold}progress{accent-color:#09755f;width:100%;height:10px}canvas{width:100%;height:106px}p{font-size:14px;color:#49615d}a{color:#076957}footer{margin-top:20px;border-top:1px solid #becbc6;padding-top:12px} @media(max-width:910px){section{display:block}aside{margin-top:18px}header{flex-wrap:wrap}}
</style>
<header><small>LABTWIN　/　VERSION B　　 UNITREE G1</small><small>ISAAC SIM　 ·　 50 Hz 측정　 /　 25 fps 재생</small></header>
<h1>연구실에서 에스프레소 한 잔</h1>
<section><article><video id="movie" controls playsinline preload="metadata" poster="frames/g1_2510.png" src="G1_delivery.mp4"></video><div id="sub"></div>
<nav id="chapters"></nav><p>장면 버튼을 누르면 해당 구간부터 재생합니다. 원본 시각은 촬영 영상에서 대응하는 장면의 대략적인 위치입니다. 대기 시간을 줄였고 원본의 종이컵은 색으로 구분한 손잡이 컵으로 바꿨습니다.</p></article>
<aside><small id="timer"></small><h2 id="title"></h2><div id="metrics"></div>
<h2>누적 유출량 추정</h2><canvas width="620" height="212" id="plot"></canvas>
<div class="metric">기록한 팔 동작<output id="loss1"></output></div><div class="metric">보정한 팔 동작<output id="loss2"></output></div>
<p>두 곡선은 같은 걸음에서 계산한 모델 추정치입니다. 오른팔 보정은 물리 시뮬레이션 후에 적용했습니다. 큰 파고 구간은 정확도가 낮습니다.</p></aside></section>
<footer><h2>실험 범위</h2><p>보행은 NVIDIA의 G1 정책, 손 조작은 역기구학과 순서 제어로 수행했습니다. 조작 중 골반 고정과 가상 손잡이 결합을 사용했습니다. 원두 확인은 덮개를 여닫는 동작까지 구현했습니다. PPO 학습은 별도 실험입니다.</p>
<a href="README.md">실행 방법</a>　·　<a href="recipe.json">원본 궤적 지표</a>　·　<a href="recipe_ik.json">보정 궤적 지표</a>　·　<a href="pilot/report.json">PPO 기록</a></footer>
<script>const stages=STAGES,data=TELEMETRY,v=document.querySelector('video'),q=id=>document.getElementById(id),ctx=q('plot').getContext('2d');
stages.forEach(([t,n],i)=>{let b=document.createElement('button');b.textContent=String(i+1).padStart(2,'0')+'  '+n;b.onclick=()=>{v.currentTime=t;v.play()};q('chapters').appendChild(b)});
let last=-1;
function tick(){let t=v.currentTime,i=Math.min(data.length-1,Math.round(t*50)),a=data[i],k=stages.findLastIndex(s=>s[0]<=t),s=stages[k];
if(k!==last){q('sub').innerHTML='<b>'+s[1]+'</b>'+s[2];q('title').textContent=s[1];[...q('chapters').children].forEach((b,j)=>b.classList.toggle('on',j===k));last=k}
q('timer').textContent='시뮬레이션 '+t.toFixed(2)+' s　/　원본 '+s[3];
q('metrics').innerHTML=['세척수 받기','커피 추출','전원','×2','강도','에스프레소','커피 잔량 추정','가장자리 파고'].map((n,j)=>'<div class="metric">'+n+'<output>'+(j<2?Math.round(a[j]*100)+' %':j<6?Math.max(0,a[j]).toFixed(1)+' mm':j===6?Math.max(0,a[1]*156.992-a[6]).toFixed(1)+' mL':a[8].toFixed(1)+' mm')+'</output></div>').join('');
ctx.clearRect(0,0,620,212);ctx.fillStyle='#f4f6f4';ctx.fillRect(0,0,620,212);
for(let j of [7,6]){ctx.strokeStyle=j===7?'#c47748':'#09755f';ctx.lineWidth=5;ctx.beginPath();for(let l=0;l<=i;l+=2)ctx.lineTo(l/data.length*620,205-data[l][j]*1.24);ctx.stroke()}
q('loss1').textContent=a[7].toFixed(2)+' mL';q('loss2').textContent=a[6].toFixed(2)+' mL'}
tick();v.ontimeupdate=tick;v.onseeked=tick;setInterval(()=>{if(!v.paused)tick()},60)</script></html>"""
(base/'index.html').write_text(page.replace('STAGES',json.dumps(stage,ensure_ascii=False)).replace('TELEMETRY',json.dumps(telemetry.round(4).tolist(),separators=(',',':'))))
