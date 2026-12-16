const fs=require('fs');const CE=require('../web/ce.js');
const t0=Date.now();CE.init(fs.readFileSync(process.argv[2],'utf8'));const tl=Date.now()-t0;
const ref=JSON.parse(fs.readFileSync(process.argv[3]));
let idBad=0,maxDeq=0,maxFp=0,t1=Date.now();const jsS=[],fp=[];
for(const r of ref){const p=CE._pairIds(r.q,r.s,128);if(p.ids.join()!==r.ids.join()){idBad++;if(idBad<=3)console.log('TOKEN MISMATCH',JSON.stringify(r.q).slice(0,50),JSON.stringify(r.s).slice(0,60));continue;}
 const s=CE._forward(p.ids,p.tt);jsS.push(s);fp.push(r.fp32);maxDeq=Math.max(maxDeq,Math.abs(s-r.deq));maxFp=Math.max(maxFp,Math.abs(s-r.fp32));}
console.log('pairs',ref.length,'token-mismatches',idBad,'| max|js-dequantised torch| %s | max|js-fp32 torch| %s | load %d ms, %d ms/pair',maxDeq.toFixed(6),maxFp.toFixed(4),tl,((Date.now()-t1)/ref.length).toFixed(2));
