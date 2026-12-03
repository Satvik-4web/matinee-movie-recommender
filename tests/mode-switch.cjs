const {JSDOM}=require('jsdom');
const fs=require('fs');
const assert=require('node:assert/strict');
const root=require('node:path').resolve(__dirname,'..');
const html=fs.readFileSync(root+'/templates/index.html','utf8');
const dom=new JSDOM(html,{url:'http://localhost',runScripts:'outside-only'});
const w=dom.window; const calls=[];
const film={id:1,title:'Toy Story',year:1995,genres:['Animation'],primary_genre:'Animation',poster_url:'',rating:4};
w.fetch=async (url,options={})=>{
  const body=options.body?JSON.parse(options.body):null;calls.push({url,body});
  let data=url==='/api/home'?{sections:[]} : url.startsWith('/api/search')?{results:[film]} : {movies:[],weights:{content:1,collaborative:0,popularity:0},fallback:body?.mode==='content'?null:'content'};
  return {ok:true,json:async()=>data};
};
w.eval(fs.readFileSync(root+'/static/app.js','utf8'));
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
(async()=>{
 await wait(20);
 const search=w.document.getElementById('similarSearchInput');search.value='Toy';search.dispatchEvent(new w.Event('input'));
 await wait(250);w.document.querySelector('.autocomplete-item').click();await wait(20);
 assert.equal(calls.at(-1).url,'/api/personalized');assert.deepEqual(calls.at(-1).body.liked_ids,[1]);
 const mode=w.document.getElementById('tasteMode');
 for(const value of ['content','collaborative','hybrid']){mode.value=value;mode.dispatchEvent(new w.Event('change'));await wait(20);assert.equal(calls.at(-1).body.mode,value);assert.deepEqual(calls.at(-1).body.liked_ids,[1]);}
 assert.match(w.document.querySelector('.recommendation-notice').textContent,/no usable audience overlap/);
 w.document.getElementById('tasteRecommend').click();await wait(20);
 assert.deepEqual(calls.at(-1).body.liked_ids,[]);
 mode.value='content';mode.dispatchEvent(new w.Event('change'));await wait(20);
 assert.equal(calls.at(-1).body.mode,'content');
 assert(!calls.some(call=>call.url.startsWith('/api/recommend/')));
 console.log('PASS: single-seed selected mode, automatic refresh for all modes, visible fallback notice, favourites mode changes, no legacy endpoint requests.');
 w.close();
})().catch(e=>{console.error(e);process.exit(1)});
