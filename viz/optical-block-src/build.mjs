import {build} from 'esbuild';
import {readFile,writeFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const dir=path.dirname(fileURLToPath(import.meta.url));
const result=await build({entryPoints:[path.join(dir,'scene.js')],bundle:true,format:'iife',target:['es2020'],minify:true,legalComments:'inline',write:false,logLevel:'warning'});
const js=result.outputFiles[0].text.replace(/<\/script/gi,'<\\/script');
const template=await readFile(path.join(dir,'page.html'),'utf8');
if(!template.includes('/*__BUNDLE__*/'))throw new Error('Missing bundle slot');
const license=await readFile(path.join(dir,'node_modules/three/LICENSE'),'utf8');
let html=template.replace('/*__BUNDLE__*/',()=>js).replace('</head>','<!-- Bundled three.js / OrbitControls license:\n'+license+'\n-->\n</head>');
const reportPath=path.resolve(dir,'../../reports/system_levers/index.html');
try{
 const report=await readFile(reportPath,'utf8');
 const encoded=report.replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
 html=html.replace('<!--__LEVER_REPORT__-->',()=>'<iframe title="Levers, evidence and test protocols" srcdoc="'+encoded+'" loading="lazy" style="width:100%;height:85vh;min-height:560px;border:1px solid var(--line);border-radius:10px;background:#f2f3ed"></iframe>');
}catch(error){
 if(error.code!=='ENOENT')throw error;
 html=html.replace('<!--__LEVER_REPORT__-->','<p>The research report has not been built yet.</p>');
}
const output=path.resolve(dir,'../optical-matrix-block.html');
await writeFile(output,html);
console.log(JSON.stringify({output,bytes:Buffer.byteLength(html),selfContained:true}));

