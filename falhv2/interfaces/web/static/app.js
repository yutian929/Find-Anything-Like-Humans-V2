const canvas = document.getElementById('scene');
let world = null, cloud = null, gridImage = null, gridKey = null;
let orbit = {azimuth: -0.72, elevation: 0.78, zoom: 1};
let worldBusy = false, cloudBusy = false, poseBusy = false;

function setupCanvas() {
  const dpr = devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
  if (canvas.width !== Math.round(width*dpr) || canvas.height !== Math.round(height*dpr)) {
    canvas.width = Math.round(width*dpr); canvas.height = Math.round(height*dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
  ctx.fillStyle='#303030';ctx.fillRect(0,0,width,height);
  return {ctx,width,height,dpr};
}
function rawProjection(p,center){
  const dx=p[0]-center[0],dy=p[1]-center[1],dz=p[2]-center[2];
  const ca=Math.cos(orbit.azimuth),sa=Math.sin(orbit.azimuth),ce=Math.cos(orbit.elevation),se=Math.sin(orbit.elevation);
  const right=ca*dx-sa*dy,forward=sa*dx+ca*dy;
  // Canvas Y grows down. Forward points recede, and nearer points draw last.
  return [right,-se*forward-ce*dz,-ce*forward+se*dz];
}
function floorCorners(grid){
  if(!grid)return [];
  const [x,y]=grid.origin,w=grid.width*grid.resolution,h=grid.height*grid.resolution;
  return [[x,y+h,0],[x+w,y+h,0],[x+w,y,0],[x,y,0]];
}
function geometry(width,height){
  const points=cloud?.points||[],boxes=world?.objects?.boxes||[],all=[...points,...floorCorners(world?.grid)];
  for(const b of boxes)all.push(...b.corners_map);
  if(world?.pose)all.push([world.pose.x,world.pose.y,0]);
  if(!all.length)return null;
  const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  for(const p of all)for(let i=0;i<3;i++){lo[i]=Math.min(lo[i],p[i]);hi[i]=Math.max(hi[i],p[i])}
  const center=lo.map((v,i)=>(v+hi[i])/2);
  let minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  for(const p of all){const q=rawProjection(p,center);minX=Math.min(minX,q[0]);maxX=Math.max(maxX,q[0]);minY=Math.min(minY,q[1]);maxY=Math.max(maxY,q[1])}
  const scale=Math.min((width-70)/Math.max(.1,maxX-minX),(height-70)/Math.max(.1,maxY-minY))*orbit.zoom;
  return {center,scale,offsetX:(minX+maxX)/2,offsetY:(minY+maxY)/2};
}
function project(p,g,w,h){const q=rawProjection(p,g.center);return [w/2+(q[0]-g.offsetX)*g.scale,h/2+(q[1]-g.offsetY)*g.scale,q[2]]}

function raster(grid){
  const key=grid.content_sha256||grid.revision;if(gridImage&&gridKey===key)return gridImage;
  const image=document.createElement('canvas');image.width=grid.width;image.height=grid.height;
  const ctx=image.getContext('2d'),rgba=ctx.createImageData(grid.width,grid.height),colors={'.':[235,235,235],'#':[16,16,16],'?':[112,112,112]};
  for(let y=0;y<grid.height;y++)for(let x=0;x<grid.width;x++){const c=colors[grid.rows[y][x]]||colors['?'],i=(y*grid.width+x)*4;rgba.data[i]=c[0];rgba.data[i+1]=c[1];rgba.data[i+2]=c[2];rgba.data[i+3]=255}
  ctx.putImageData(rgba,0,0);gridImage=image;gridKey=key;return image;
}
function drawFloor(ctx,grid,g,w,h,dpr){
  const [tl,tr,br,bl]=floorCorners(grid).map(p=>project(p,g,w,h));
  ctx.save();ctx.globalAlpha=1;ctx.imageSmoothingEnabled=false;
  ctx.setTransform(dpr*(tr[0]-tl[0])/grid.width,dpr*(tr[1]-tl[1])/grid.width,dpr*(bl[0]-tl[0])/grid.height,dpr*(bl[1]-tl[1])/grid.height,dpr*tl[0],dpr*tl[1]);
  ctx.drawImage(raster(grid),0,0);ctx.restore();
  ctx.strokeStyle='#8c8c8c';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(tl[0],tl[1]);for(const p of [tr,br,bl])ctx.lineTo(p[0],p[1]);ctx.closePath();ctx.stroke();
}
function drawBox(ctx,box,g,w,h){
  const corners=box.corners_map;if(corners.length!==8)return;
  const zlo=Math.min(...corners.map(p=>p[2])),zhi=Math.max(...corners.map(p=>p[2]));
  const groups=[corners.filter(p=>Math.abs(p[2]-zlo)<.01),corners.filter(p=>Math.abs(p[2]-zhi)<.01)];
  if(groups.some(a=>a.length!==4))return;
  const cx=corners.reduce((s,p)=>s+p[0],0)/8,cy=corners.reduce((s,p)=>s+p[1],0)/8;
  for(const group of groups)group.sort((a,b)=>Math.atan2(a[1]-cy,a[0]-cx)-Math.atan2(b[1]-cy,b[0]-cx));
  ctx.strokeStyle='#00bd44';ctx.globalAlpha=.9;ctx.lineWidth=1.3;
  for(const group of groups){ctx.beginPath();group.forEach((p,i)=>{const q=project(p,g,w,h);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1])});ctx.closePath();ctx.stroke()}
  for(let i=0;i<4;i++){const a=project(groups[0][i],g,w,h),b=project(groups[1][i],g,w,h);ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke()}
  ctx.globalAlpha=1;
}
function drawAnchor(ctx,a,g,w,h){
  const start=project([a.position[0],a.position[1],.03],g,w,h);
  const end=project([a.position[0]+Math.cos(a.yaw_rad)*.32,a.position[1]+Math.sin(a.yaw_rad)*.32,.03],g,w,h);
  const color={fresh:'#248c36',unvisited:'#b87800',stale:'#c43b32'}[a.status]||'#555555';
  ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(start[0],start[1]);ctx.lineTo(end[0],end[1]);ctx.stroke();
  const angle=Math.atan2(end[1]-start[1],end[0]-start[0]);ctx.beginPath();ctx.moveTo(end[0],end[1]);ctx.lineTo(end[0]-7*Math.cos(angle-.45),end[1]-7*Math.sin(angle-.45));ctx.lineTo(end[0]-7*Math.cos(angle+.45),end[1]-7*Math.sin(angle+.45));ctx.closePath();ctx.fill();
  ctx.beginPath();ctx.arc(start[0],start[1],5,0,Math.PI*2);ctx.fillStyle='#303030';ctx.fill();ctx.strokeStyle=color;ctx.stroke();
}
function drawRobot(ctx,pose,g,w,h){
  const start=project([pose.x,pose.y,.08],g,w,h);
  const end=project([pose.x+Math.cos(pose.yaw_rad)*.55,pose.y+Math.sin(pose.yaw_rad)*.55,.08],g,w,h);
  const angle=Math.atan2(end[1]-start[1],end[0]-start[0]);
  const ux=Math.cos(angle),uy=Math.sin(angle),nx=-uy,ny=ux;
  const length=Math.max(28,Math.min(44,Math.hypot(end[0]-start[0],end[1]-start[1])));
  const tip=[start[0]+ux*length,start[1]+uy*length];
  const neck=[tip[0]-ux*14,tip[1]-uy*14];
  ctx.beginPath();ctx.moveTo(tip[0],tip[1]);
  ctx.lineTo(neck[0]+nx*9,neck[1]+ny*9);
  ctx.lineTo(neck[0]+nx*3,neck[1]+ny*3);
  ctx.lineTo(start[0]+nx*3,start[1]+ny*3);
  ctx.lineTo(start[0]-nx*3,start[1]-ny*3);
  ctx.lineTo(neck[0]-nx*3,neck[1]-ny*3);
  ctx.lineTo(neck[0]-nx*9,neck[1]-ny*9);
  ctx.closePath();ctx.fillStyle='#1976d2';ctx.fill();ctx.strokeStyle='#ffffff';ctx.lineWidth=2;ctx.stroke();
  ctx.beginPath();ctx.arc(start[0],start[1],9,0,Math.PI*2);ctx.fillStyle='#1976d2';ctx.fill();ctx.strokeStyle='#ffffff';ctx.lineWidth=2;ctx.stroke();
}
function drawScene(){
  const {ctx,width,height,dpr}=setupCanvas(),g=geometry(width,height);
  if(!g){ctx.fillStyle='#dddddd';ctx.font='13px system-ui';ctx.textAlign='center';ctx.fillText('等待地图数据',width/2,height/2);return}
  if(world?.grid)drawFloor(ctx,world.grid,g,width,height,dpr);
  const points=(cloud?.points||[]).map(p=>({p,q:project(p,g,width,height)})).sort((a,b)=>a.q[2]-b.q[2]);
  ctx.globalAlpha=1;
  for(const {p,q} of points){const [x,y]=q;if(x<-3||y<-3||x>width+3||y>height+3)continue;ctx.fillStyle=`rgb(${p[3]},${p[4]},${p[5]})`;ctx.fillRect(x,y,2,2)}
  ctx.globalAlpha=1;
  for(const box of world?.objects?.boxes||[])drawBox(ctx,box,g,width,height);
  for(const a of world?.anchors||[])drawAnchor(ctx,a,g,width,height);
  if(world?.pose)drawRobot(ctx,world.pose,g,width,height);
}
async function refreshWorld(){
  if(document.hidden||worldBusy)return;worldBusy=true;
  try{const res=await fetch('/api/world',{cache:'no-store'});if(!res.ok)throw Error(`HTTP ${res.status}`);world=await res.json();drawScene()}
  catch(e){console.error('地图读取失败',e)}
  finally{worldBusy=false}
}
async function refreshCloud(){
  if(document.hidden||cloudBusy)return;cloudBusy=true;
  try{const res=await fetch('/api/cloud',{cache:'no-store'});if(!res.ok)throw Error(`HTTP ${res.status}`);cloud=await res.json();drawScene()}
  catch(e){console.error('点云读取失败',e)}
  finally{cloudBusy=false}
}
async function refreshPose(){
  if(document.hidden||poseBusy||!world)return;poseBusy=true;
  try{const res=await fetch('/api/pose',{cache:'no-store'});if(!res.ok)throw Error(`HTTP ${res.status}`);world.pose=await res.json();drawScene()}
  catch(e){world.pose=null;drawScene()}
  finally{poseBusy=false}
}
let drag=null;
canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY,azimuth:orbit.azimuth,elevation:orbit.elevation};canvas.setPointerCapture(e.pointerId)});
canvas.addEventListener('pointermove',e=>{if(!drag||e.buttons!==1)return;orbit.azimuth=drag.azimuth+(e.clientX-drag.x)*.008;orbit.elevation=Math.max(.1,Math.min(1.48,drag.elevation+(e.clientY-drag.y)*.008));drawScene()});
canvas.addEventListener('pointerup',()=>drag=null);canvas.addEventListener('pointercancel',()=>drag=null);
canvas.addEventListener('wheel',e=>{e.preventDefault();orbit.zoom=Math.max(.5,Math.min(4,orbit.zoom*(e.deltaY<0?1.12:1/1.12)));drawScene()},{passive:false});
window.addEventListener('resize',drawScene);
async function start(){
  let intervals={map_refresh_s:10,cloud_refresh_s:30,pose_refresh_s:2};
  try{const res=await fetch('/api/config',{cache:'no-store'});if(!res.ok)throw Error(`HTTP ${res.status}`);intervals=(await res.json()).refresh_intervals_s}
  catch(e){console.error('可视化配置读取失败，使用默认刷新间隔',e)}
  refreshWorld();refreshCloud();
  setInterval(refreshPose,intervals.pose_refresh_s*1000);
  setInterval(refreshWorld,intervals.map_refresh_s*1000);
  setInterval(refreshCloud,intervals.cloud_refresh_s*1000);
}
start();
document.addEventListener('visibilitychange',()=>{if(!document.hidden){refreshWorld();refreshCloud();refreshPose()}});
