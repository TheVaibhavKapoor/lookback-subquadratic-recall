// Usage: node teaser.js WORKDIR
// Renders a music-only teaser from chosen stretches of the explainer, without subtitles.
const {chromium}=require('playwright'); const fs=require('fs'); const path=require('path');
// [from, to] in explainer seconds: attention arcs, MQAR, the three budgets + logo, the plateau, study-2 curves, accuracy bars, outro
const CUTS=[[3.0,9.0],[25.0,31.0],[50.0,56.5],[72.5,78.0],[84.5,89.5],[91.0,96.5],[100.0,104.5],[109.2,113.2]];
(async()=>{
  const W=path.resolve(process.argv[2]); const tl=fs.readFileSync(path.join(W,'timeline.json'),'utf8');
  const html=fs.readFileSync(path.join(__dirname,'narrated.html'),'utf8').replace('/*TIMELINE*/null',tl)
    .replace('</style>','.sub{display:none!important}</style>');
  const page=path.join(W,'teaser.html'); fs.writeFileSync(page,html);
  const b=await chromium.launch(); const p=await b.newPage({viewport:{width:1920,height:1080}});
  await p.goto('file://'+page); await p.evaluate(()=>document.fonts.ready);
  const out=path.join(W,'tframes'); fs.mkdirSync(out,{recursive:true}); let k=0;
  for(const [a,z] of CUTS){ const n=Math.round((z-a)*30);
    for(let i=0;i<n;i++){ await p.evaluate(t=>renderAt(t),a+i/30);
      await p.screenshot({path:path.join(out,`f${String(k++).padStart(5,'0')}.png`)}); } }
  console.log('teaser frames',k,(k/30).toFixed(1)+' s'); await b.close(); })();
