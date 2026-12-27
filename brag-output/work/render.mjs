// node render.mjs still t1 t2 ...   |   node render.mjs frames from to
import puppeteer from 'puppeteer-core'; import fs from 'fs';
const [mode,...a]=process.argv.slice(2),here=new URL('.',import.meta.url).pathname;
const b=await puppeteer.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--allow-file-access-from-files','--force-color-profile=srgb','--hide-scrollbars','--no-sandbox'],defaultViewport:{width:1920,height:1080}});
const pg=await b.newPage();pg.on('pageerror',e=>console.error('PAGE',e.message));await pg.goto('file://'+here+'comp.html');await pg.evaluate(()=>window.ready);
const list=mode==='still'?a.map(Number).map(t=>[t,`still-${t.toFixed(2)}.jpg`]):Array.from({length:a[1]-a[0]},(_,i)=>+a[0]+i).map(i=>[i/60,`out/${String(i).padStart(5,'0')}.jpg`]);
fs.mkdirSync(here+'out',{recursive:true});
for(const[t,f]of list){await pg.evaluate(t=>window.seek(t),t);await pg.screenshot({path:here+f,type:'jpeg',quality:mode==='still'?85:98,optimizeForSpeed:true})}
await b.close();
