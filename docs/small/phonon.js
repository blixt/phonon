var Yt=Uint8Array.fromBase64||(()=>{for(var n=new Uint8Array(128),t=0;t<64;t++)n[t<26?t+65:t<52?t+71:t<62?t-4:t*4-205]=t;return e=>{for(var r=e.length,o=new Uint8Array((r-(e[r-1]=="=")-(e[r-2]=="="))*3/4|0),s=0,i=0;s<r;){var a=n[e.charCodeAt(s++)],f=n[e.charCodeAt(s++)],l=n[e.charCodeAt(s++)],u=n[e.charCodeAt(s++)];o[i++]=a<<2|f>>4,o[i++]=f<<4|l>>2,o[i++]=l<<6|u}return o}})();async function Ht(n){let t=n instanceof Response?n:await fetch(n);if(!t.ok||!t.body)throw Error("HTTP "+t.status);let e=t.body.getReader(),r=[],o=0,s=1/0;for(;o<s;){let{value:u,done:c}=await e.read();if(c)throw Error("truncated model header");if(r.push(u),o+=u.length,o>=8&&!Number.isFinite(s)){let d=new Uint8Array(8),m=0;for(let y of r){let g=y.subarray(0,8-m);d.set(g,m),m+=g.length}let w=new DataView(d.buffer);if(w.getUint32(0,!0)!==1346915889)throw Error("invalid model");if(s=w.getUint32(4,!0)+8,s>2e6)throw Error("oversize header")}}let i=new Uint8Array(o),a=0;for(let u of r)i.set(u,a),a+=u.length;let f=JSON.parse(new TextDecoder().decode(i.subarray(8,s)));if(!Number.isSafeInteger(f.packed)||f.packed<=0||f.packed>16e7||![1,2].includes(f.version)||!Number.isSafeInteger(f.bytes)||f.bytes<=0||f.bytes>128e6||f.size>16e7||!Number.isSafeInteger(f.size)||f.size<f.bytes)throw Error("unsupported layout");let l=(async()=>{let u=new Uint8Array(s+f.packed);for(u.set(i);;){let{value:c,done:d}=await e.read();if(d)break;u.set(c,o),o+=c.length}if(o!==u.length)throw Error("incomplete weights");return u.buffer})();return l.catch(()=>{}),{h:f,body:l}}function Ke(n){let t=0;for(let o=1;o<n.length;o++)n[o]>n[t]&&(t=o);let e=0,r=0;for(let o=Math.max(0,t-2);o<Math.min(n.length,t+3);o++){let s=Math.exp(n[o]-n[t]);e+=s*o,r+=s}return e/r}function Ie(n){let t=[],e=[];function r(){e.length&&(t.at(-1).text+=new TextDecoder().decode(new Uint8Array(e))),e=[]}return n.forEach((o,s)=>{(!t.length||o.startsWith("\u2581")&&t.at(-1).text!=="")&&(r(),t.push({index:s,text:""}));let i=o.match(/^<0x([\dA-F]{2})>$/);i?e.push(parseInt(i[1],16)):(r(),t.at(-1).text+=o.replace(/^▁/,""))}),r(),t.filter(o=>o.text)}function Xt(n,t,e,r){let o=Ie(n),s=0,i=0,a=1,f=0,l=0;o.length&&(o[0].start=0);function u(c){let d=o[f++];r({text:d.text,start:e+d.start,end:e+c})}return{row(c){let d=Ke(c);if(i===0){s=d,i++;return}i===1&&(s=Math.min(s,d));let m=Math.max(s,d);for(;a<o.length&&o[a].index-.5<=m;){let w=o[a].index-.5,y=m>s?Math.max(0,(w-s)/(m-s)):0;o[a++].start=(i-.5+t+y)*.08}s=m,i++},audio(c){l+=c.length;let d=l/24e3;for(;f+1<a&&o[f+1].start<=d;)u(o[f+1].start)},finish(){let c=l/24e3;for(;f<o.length;){let d=o[f];d.start=Math.min(c,d.start??c),u(Math.min(c,o[f+1]?.start??c))}}}}var Qt={"67c637d6-e100":{head:4,lag:2.5},rh192x4_21ea5620:{head:8,lag:2},"755672bb_h192x4":{head:13,lag:2.5}};var Le=new TextEncoder;function Jt({model:{vocab:n}}){let t=n.map(([s])=>s),e=new Map,r=new Map;for(let[s,[i,a]]of n.entries()){let f=i.match(/^<0x([A-F0-9]{2})>$/);if(f){e.set(parseInt(f[1],16),s);continue}if(i.startsWith("\0"))continue;let l=r;for(let u of i)l.has(u)||l.set(u,new Map),l=l.get(u);l.match={id:s,score:a}}function o(s){let i=[..."\u2581"+s],a=[{cost:0}];for(let l=0;l<i.length;l++){let u=r;for(let c=l;c<i.length&&(u=u.get(i[c]),!!u);c++){if(!u.match)continue;let d=a[l].cost-u.match.score;(!a[c+1]||d<a[c+1].cost)&&(a[c+1]={cost:d,prev:l,ids:[u.match.id]})}a[l+1]||(a[l+1]={cost:a[l].cost+100,prev:l,ids:[...Le.encode(i[l])].map(c=>e.get(c)??0)})}let f=[];for(let l=i.length;l;l=a[l].prev)f.push(a[l].ids);return f.reverse().flat()}return{pieces:t,encode:s=>s.split(" ").flatMap(o)}}function zt(n,t){let e=t.trim().replace(/\s+/gu," ");if(!e)throw Error("Empty text");let r=[];for(let o of e.split(/(?<=[.!?]) /u)){let s=r.at(-1)+" "+o;r.length&&n.encode(s).length<=50?r[r.length-1]=s:r.push(o)}return r.flatMap(o=>{let s=o[0].toUpperCase()+o.slice(1)+(/[\p{L}\p{N}]$/u.test(o)?".":""),i=n.encode(s),a=[];for(let f=0;f<i.length;f+=200){let l=i.slice(f,f+200);a.push({tokens:l,framesAfterEos:s.split(" ").length<=4?3:1,frameBudget:Math.ceil((l.length/3+2)*12.5)})}return a})}var Ve=new Uint8Array([0,97,115,109,1,0,0,0,1,5,1,96,0,1,123,3,2,1,0,10,61,1,59,0,253,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,253,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,253,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,253,133,2,11]);function Zt(){try{return WebAssembly.validate(Ve)}catch{return!1}}function te(n,t){let e=new DataView(n);if(e.getUint32(0,!0)!==1346915889)throw Error("expected a Phonon web file");let r=8+e.getUint32(4,!0),o=t??JSON.parse(new TextDecoder().decode(new Uint8Array(n,8,r-8)));if(![1,2].includes(o.version)||o.size>16e7||o.size<0)throw Error("unsupported layout");let s=new Uint8Array(o.size),i=new Uint8Array(n,r);for(let[f,l,u,c,d,m]of o.spans){if(!c){s.set(new Uint8Array(n,r+l,u),f);continue}if(c===16){if(l+2*u>i.length)throw Error("truncated matrix");for(let g=0;g<u;g++)s[f+g*2]=i[l+g],s[f+g*2+1]=i[l+g+u];continue}let w=new Float16Array(s.buffer,f,u),y=(1<<c-1)-1;for(let g=0;g<u;g+=32){let p=e.getFloat16(r+d+g/16,!0);if(m!==1)throw Error("Unexpected matrix format");for(let b=g;b<g+32;b++)w[b]=(i[l+b]-y)*p}}let a={};for(let[f,[l,u,c]]of Object.entries(o.fields))if(c==="bf16"){let d=new Uint16Array(s.buffer,l,u),m=new Uint32Array(u);for(let w=0;w<u;w++)m[w]=d[w]<<16;a[f]=new Float32Array(m.buffer)}else a[f]=c?new Float16Array(s.buffer,l,u):new Float32Array(s.buffer,l,u);if(a.simdXor&&!Zt()){let f=c=>new Uint32Array(c.buffer,c.byteOffset,c.length),l=f(a.simdXor),u=f(a.rows);if(l.length!==u.length)throw Error("invalid SIMD voice delta");for(let c=0;c<u.length;c++)u[c]^=l[c]}return delete a.simdXor,{h:o,host:a,words:new Uint8Array(s.buffer,0,o.bytes)}}var Q={F32:0,F16:1,Q8_0:8,BF16:30},De={[Q.F32]:4,[Q.F16]:2,[Q.BF16]:2};function ee(n){let t=new DataView(n.buffer,n.byteOffset,n.byteLength),e=0,r=()=>{let w=t.getUint32(e,!0);return e+=4,w},o=()=>{let w=Number(t.getBigUint64(e,!0));return e+=8,w},s=()=>{let w=o(),y=new TextDecoder().decode(n.subarray(e,e+w));return e+=w,y};if(n.length<8||r()!==1179993927)throw new Error("the weights are not a GGUF file");let i=r();if(i<2)throw new Error(`GGUF version ${i} is not supported`);let a=o(),f=o(),l={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8},u=w=>{if(w===8)return s();if(w===9){let g=r(),p=o();for(let b=0;b<p;b++)u(g);return}if(!(w in l))throw new Error(`GGUF metadata type ${w} is not supported`);let y=w===4?t.getUint32(e,!0):void 0;return e+=l[w],y},c={};for(let w=0;w<f;w++){let y=s();c[y]=u(r())}let d=new Map;for(let w=0;w<a;w++){let y=s(),g=r(),p=[];for(let _=0;_<g;_++)p.push(o());let b=r(),x=o();d.set(y,{dims:p,type:b,off:x,n:p.reduce((_,$)=>_*$,1)})}let m=Number(c["general.alignment"]??32);return{tensors:d,dataStart:Math.ceil(e/m)*m,buf:n}}function at(n,t){let e=n.tensors.get(t);if(!e)throw new Error(`the checkpoint has no tensor ${t}`);let r=e.type===Q.Q8_0?e.n/32*34:De[e.type]*e.n;if(!r)throw new Error(`tensor ${t} has unsupported type ${e.type}`);let o=n.dataStart+e.off;return n.buf.subarray(o,o+r)}var se=new Float32Array(1),Ye=new Uint32Array(se.buffer);function jt(n){let t=n>>>16&32768,e=n>>>23&255,r=n&8388607;if(e===255)return t|31744|(r?512:0);let o=e-127+15;return o>=31?t|31744:o<=0?o<-10?t:(r=(r|8388608)>>>1-o,t|r+4095+(r>>>13&1)>>>13):t|(o<<10)+(r+4095+(r>>>13&1)>>>13)}function ne(n){return se[0]=n,jt(Ye[0])}function oe(n){let t=n&32768?-1:1,e=n>>10&31,r=n&1023;return e===0?t*r*2**-24:e===31?r?NaN:t*(1/0):t*(1+r/1024)*2**(e-15)}function Y(n,t){let e=n.tensors.get(t);if(!e)throw new Error(`the checkpoint has no tensor ${t}`);let r=at(n,t),o=e.n,s=r.byteOffset%4===0;if(e.type===Q.F32)return s?new Float32Array(r.buffer,r.byteOffset,o).slice():new Float32Array(r.slice().buffer);if(e.type===Q.BF16){let i=s?new Uint16Array(r.buffer,r.byteOffset,o):new Uint16Array(r.slice().buffer),a=new Uint32Array(o);for(let f=0;f<o;f++)a[f]=i[f]<<16;return new Float32Array(a.buffer)}if(e.type===Q.F16){let i=s?new Uint16Array(r.buffer,r.byteOffset,o):new Uint16Array(r.slice().buffer);return Float32Array.from(i,oe)}if(e.type===Q.Q8_0){let i=new DataView(r.buffer,r.byteOffset,r.byteLength),a=new Float32Array(o);for(let f=0;f<o/32;f++){let l=oe(i.getUint16(f*34,!0));for(let u=0;u<32;u++)a[f*32+u]=l*i.getInt8(f*34+2+u)}return a}throw new Error(`tensor ${t} has unsupported type ${e.type}`)}var Gt=class{constructor(){this.parts=[],this.words=0}push(t){this.words%4&&(this.parts.push(new Uint32Array(4-this.words%4)),this.words+=4-this.words%4);let e=this.words;return this.parts.push(t),this.words+=t.length,e}finish(){let t=new Uint32Array(Math.ceil(this.words/4)*4),e=0;for(let r of this.parts)t.set(r,e),e+=r.length;return this.parts=[],t}f32(t){return this.push(new Uint32Array(new Float32Array(t).buffer))}f16(t){let e=t instanceof Float32Array?t:new Float32Array(t),r=new Uint32Array(e.buffer,e.byteOffset,e.length),o=r.length,s=new Uint32Array(o+1>>1),i=o&-2;for(let a=0;a<i;a+=2)s[a>>1]=(jt(r[a])|jt(r[a+1])<<16)>>>0;return i<o&&(s[i>>1]=jt(r[i])>>>0),{wo:this.push(s)/4}}q8(t){let e=t.length/34,r=new Uint8Array(e*32),o=new Uint32Array(Math.ceil(e/2));for(let i=0;i<e;i++)o[i>>1]|=(t[i*34]|t[i*34+1]<<8)<<(i&1)*16,r.set(t.subarray(i*34+2,i*34+34),i*32);return{wo:this.push(new Uint32Array(r.buffer))/4,so:this.push(o)}}},re=(...n)=>{let t=new Float32Array(n.reduce((r,o)=>r+o.length,0)),e=0;for(let r of n)t.set(r,e),e+=r.length;return t};function He(n,t){let e=(s,i)=>{let a=`flow_lm.flow_net.time_embed.${s}`,f=Y(n,`${a}.freqs`),l=Y(n,`${a}.mlp.0.weight`),u=Y(n,`${a}.mlp.0.bias`),c=Y(n,`${a}.mlp.2.weight`),d=Y(n,`${a}.mlp.2.bias`),m=Y(n,`${a}.mlp.3.alpha`),w=f.length,y=new Float32Array(w*2);for(let _=0;_<w;_++)y[_]=Math.cos(i*f[_]),y[w+_]=Math.sin(i*f[_]);let g=u.length,p=new Float32Array(g);for(let _=0;_<g;_++){let $=u[_];for(let k=0;k<y.length;k++)$+=l[_*y.length+k]*y[k];p[_]=$/(1+Math.exp(-$))}let b=new Float32Array(g);for(let _=0;_<g;_++){let $=d[_];for(let k=0;k<g;k++)$+=c[_*g+k]*p[k];b[_]=$}let x;if(t==="rms")x=Math.sqrt(b.reduce((_,$)=>_+$*$,0)/g+1e-5);else{let _=b.reduce(($,k)=>$+k,0)/g;x=Math.sqrt(b.reduce(($,k)=>$+(k-_)**2,0)/(g-1)+1e-5)}return b.map((_,$)=>_/x*m[$])},r=e(0,0),o=e(1,1);return r.map((s,i)=>(s+o[i])/2)}function ie(n,t){let e=t.flow_lm,r=new Gt,o=g=>Y(n,g),s=[];for(let g=0;g<e.num_layers;g++){let p=`flow_lm.transformer.layers.${g}`;s.push({qkv:r.q8(at(n,`${p}.self_attn.in_proj.weight`)),out:r.q8(at(n,`${p}.self_attn.out_proj.weight`)),fc1:r.q8(at(n,`${p}.linear1.weight`)),fc2:r.q8(at(n,`${p}.linear2.weight`)),n1w:r.f32(o(`${p}.norm1.weight`)),n1b:r.f32(o(`${p}.norm1.bias`)),n2w:r.f32(o(`${p}.norm2.weight`)),n2b:r.f32(o(`${p}.norm2.bias`))})}let i="flow_lm.flow_net",f=(e.flow_type??"lsd")==="lsd"?He(n,e.time_rms_norm??"rms_var"):null,l=o(`${i}.cond_embed.bias`),u={cond:{...r.f16(o(`${i}.cond_embed.weight`)),bo:r.f32(f?l.map((g,p)=>g+f[p]):l)},inproj:{...r.f16(o(`${i}.input_proj.weight`)),bo:r.f32(o(`${i}.input_proj.bias`))},blocks:[]},c=[],d=[];for(let g=0;g<e.flow_depth;g++){let p=`${i}.res_blocks.${g}`;c.push(o(`${p}.adaLN_modulation.1.weight`)),d.push(o(`${p}.adaLN_modulation.1.bias`)),u.blocks.push({lw:r.f32(o(`${p}.in_ln.weight`)),lb:r.f32(o(`${p}.in_ln.bias`)),fc1:{...r.f16(o(`${p}.mlp.0.weight`)),bo:r.f32(o(`${p}.mlp.0.bias`))},fc2:{...r.f16(o(`${p}.mlp.2.weight`)),bo:r.f32(o(`${p}.mlp.2.bias`))}})}c.push(o(`${i}.final_layer.adaLN_modulation.1.weight`)),d.push(o(`${i}.final_layer.adaLN_modulation.1.bias`)),u.ada={...r.f16(re(...c)),bo:r.f32(re(...d)),rows:d.reduce((g,p)=>g+p.length,0)},u.final={...r.f16(o(`${i}.final_layer.linear.weight`)),bo:r.f32(o(`${i}.final_layer.linear.bias`))};let m={outNormW:r.f32(o("flow_lm.out_norm.weight")),outNormB:r.f32(o("flow_lm.out_norm.bias")),eosW:r.f32(o("flow_lm.out_eos.weight")),eosB:r.f32(o("flow_lm.out_eos.bias")),inLinear:r.f16(o("flow_lm.input_linear.weight")),cond:r.f32(new Float32Array(e.d_model))},w=Qe(n,r,t),y={bos:o("flow_lm.bos_emb"),inLinear:o("flow_lm.input_linear.weight"),embed:Xe(n,e.d_model)};return{layers:s,flow:u,top:m,codec:w,host:y,blob:r}}function Xe(n,t){let e="flow_lm.condition_provider.conditioners.transcript_in_segment",r=Y(n,`${e}.embed.weight`);if(!n.tensors.has(`${e}.output_proj.weight`))return r;let o=Y(n,`${e}.output_proj.weight`),s=o.length/t;if(!Number.isInteger(s)||r.length%s!==0)throw new Error(`${e}: an output projection of ${o.length} values does not map rows of ${r.length} to ${t}`);let i=n.tensors.has(`${e}.output_proj.bias`)?Y(n,`${e}.output_proj.bias`):new Float32Array(t),a=r.length/s,f=new Float32Array(a*t);for(let l=0;l<a;l++)for(let u=0;u<t;u++){let c=i[u];for(let d=0;d<s;d++)c+=o[u*s+d]*r[l*s+d];f[l*t+u]=c}return f}function Qe(n,t,e){let r=e.mimi,o=c=>Y(n,c),s=c=>{let d=n.tensors.get(c);if(!d)throw new Error(`the checkpoint has no tensor ${c}`);return d.dims},i=c=>{let[d,m,w]=s(`${c}.weight`),y=o(`${c}.weight`),g=new Float32Array(y.length);for(let p=0;p<w;p++)for(let b=0;b<m;b++)for(let x=0;x<d;x++)g[(p*d+x)*m+b]=y[(p*m+b)*d+x];return{...t.f16(g),bo:t.f32(o(`${c}.bias`))}},a=(c,d)=>{let[m,w,y]=s(`${c}.weight`);if(m!==2*d)throw new Error(`${c}: kernel ${m} is not twice the stride ${d}`);let g=o(`${c}.weight`),p=new Float32Array(d*w*2*y);for(let b=0;b<d;b++)for(let x=0;x<w;x++)for(let _=0;_<y;_++){let $=(b*w+x)*2*y;p[$+_]=g[(_*w+x)*m+b+d],p[$+y+_]=g[(_*w+x)*m+b]}return{...t.f16(p),wph:w*2*y/8,bo:t.f32(o(`${c}.bias`))}},f=[];for(let c=0;c<r.transformer_num_layers;c++){let d=`mimi.decoder_transformer.transformer.layers.${c}`;f.push({qkv:t.f16(o(`${d}.self_attn.in_proj.weight`)),out:t.f16(o(`${d}.self_attn.out_proj.weight`)),fc1:t.f16(o(`${d}.linear1.weight`)),fc2:t.f16(o(`${d}.linear2.weight`)),n1w:t.f32(o(`${d}.norm1.weight`)),n1b:t.f32(o(`${d}.norm1.bias`)),n2w:t.f32(o(`${d}.norm2.weight`)),n2b:t.f32(o(`${d}.norm2.bias`)),ls1:t.f32(o(`${d}.layer_scale_1.scale`)),ls2:t.f32(o(`${d}.layer_scale_2.scale`))})}let l="mimi.decoder.model",u="mimi.decoder_transformer.input_proj";return{quant:t.f16(o("mimi.quantizer.output_proj.weight")),inProj:r.transformer_d_model!==r.dimension?{...t.f16(o(`${u}.weight`)),bo:n.tensors.has(`${u}.bias`)?t.f32(o(`${u}.bias`)):null}:null,up:t.f32(o("mimi.upsample.convtr.convtr.weight")),embStd:t.f32(o("flow_lm.emb_std")),embMean:t.f32(o("flow_lm.emb_mean")),layers:f,seanet:{init:i(`${l}.0.conv`),up:[a(`${l}.2.convtr`,6),a(`${l}.5.convtr`,5),a(`${l}.8.convtr`,4)],res:[3,6,9].map(c=>[i(`${l}.${c}.block.1.conv`),i(`${l}.${c}.block.3.conv`)]),final:i(`${l}.11.conv`)}}}var G={pos:0,frame:1,end:2,stop:3,seed:4,scale:5,after:6,limit:7,cpos:8,rows:9},ut=16,vt=["wo","so","bo","lg","lb","sh","sc","ga","xo","yo","ko","a0","M","ab","arow","wph","yb","rb","lso","p0"],ue=vt.length*4,J=4,Kt=68,Et=512,Je=`struct Params {
  ${vt.map(n=>`${n}: u32,`).join(" ")}
}`,Ze=Object.entries(G).map(([n,t])=>`const ST_${n.toUpperCase()} = ${t}u;`).join(`
`);function C(n,t){let e=n?["enable subgroups;"]:[];return e.push(Je,Ze,'// "No key yet": finite, so that subtracting it never meets an infinity.',"const SENT = -3.0e38;"),t.forEach(([r,o,s],i)=>{o&&e.push(`@group(0) @binding(${i}) var<storage, ${r==="ro"?"read":"read_write"}> ${o}: array<${s}>;`)}),e.push(`@group(0) @binding(${t.length}) var<uniform> p: Params;`),e.join(`
`)}var lt=`
fn bw(i: u32) -> u32 { return W[i >> 2u][i & 3u]; }
fn bf(i: u32) -> f32 { return bitcast<f32>(W[i >> 2u][i & 3u]); }
fn bf4(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(W[i >> 2u]); }
fn bh(i: u32) -> f32 { return unpack2x16float(W[i >> 3u][(i >> 1u) & 3u])[i & 1u]; }`,It=(n=!1)=>`
fn hlo(w: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn hhi(w: vec4<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.z), unpack2x16float(w.w)); }
${n?"fn i8q(w: u32) -> vec4<f32> { return vec4<f32>(unpack4xI8(w)); }":`fn i8q(w: u32) -> vec4<f32> {
  let i = bitcast<i32>(w);
  return vec4<f32>(vec4<i32>(i << 24u, i << 16u, i << 8u, i) >> vec4<u32>(24u));
}`}`,bt=It(!1),le=`
fn erfnr(z: f32) -> f32 {
  let a = abs(z);
  let t = 1.0 / (1.0 + 0.5 * a);
  let r = t * exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806
    + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return select(r - 1.0, 1.0 - r, z >= 0.0);
}
fn gelu(v: f32) -> f32 { return 0.5 * v * (1.0 + erfnr(v * 0.70710678118654752)); }`,to=`
fn silu(v: f32) -> f32 { return v / (1.0 + exp(min(-v, 80.0))); }`,eo=`
fn elu4(v: vec4<f32>) -> vec4<f32> { return select(exp(min(v, vec4<f32>(0.0))) - 1.0, v, v > vec4<f32>(0.0)); }`,oo=n=>{let t=Math.fround(n).toPrecision(9);return/[.e]/.test(t)?t:`${t}.0`};function Ct(n){let t=Number(n);if(!(t>1))throw new Error(`RoPE base ${n} is not a number above 1`);return`
var<private> OMEGA: array<f32, 32> = array<f32, 32>(${Array.from({length:32},(r,o)=>oo(t**(-o/32))).join(", ")});
fn rot(x: vec2<f32>, a: f32) -> vec2<f32> {
  let k = round(a * 0.15915494309189535);
  let r = fma(-k, -1.7484556e-7, fma(-k, 6.2831854820251465, a));
  let c = cos(r);
  let s = sin(r);
  return vec2<f32>(x.x * c - x.y * s, x.x * s + x.y * c);
}`}function fe(n,t){return n?"fn gsum(v: f32, lid: u32) -> f32 { return subgroupAdd(v); }":`
var<workgroup> gred: array<f32, ${t}>;
var<workgroup> gred2: array<f32, ${t/4}>;
fn gsum(v: f32, lid: u32) -> f32 {
  gred[lid] = v;
  workgroupBarrier();
  let lane = lid & 31u;
  let g8 = (lid >> 5u) * 8u;
  if (lane < 8u) {
    gred2[g8 + lane] = (gred[lid] + gred[lid + 8u]) + (gred[lid + 16u] + gred[lid + 24u]);
  }
  workgroupBarrier();
  return ((gred2[g8] + gred2[g8 + 1u]) + (gred2[g8 + 2u] + gred2[g8 + 3u]))
       + ((gred2[g8 + 4u] + gred2[g8 + 5u]) + (gred2[g8 + 6u] + gred2[g8 + 7u]));
}`}function ce(n,t,e,r){let o=t===1?"f32":`vec${t}<f32>`,s=t===1?`${e}0`:`${o}(${Array.from({length:t},(f,l)=>`${e}${l}`).join(", ")})`,i=(f,l)=>t===1?`rred[${f}]`:`rred[${f}].${V[l]}`,a=[`rred[lid] = ${s};`,"workgroupBarrier();","let gb = lid & ~31u;","if (lane < 8u) { rred[lid] = (rred[lid] + rred[lid + 8u]) + (rred[lid + 16u] + rred[lid + 24u]); }","workgroupBarrier();",...Array.from({length:t},(f,l)=>`let ${r}${l} = ((${i("gb",l)} + ${i("gb + 1u",l)}) + (${i("gb + 2u",l)} + ${i("gb + 3u",l)})) + ((${i("gb + 4u",l)} + ${i("gb + 5u",l)}) + (${i("gb + 6u",l)} + ${i("gb + 7u",l)}));`)];return{decl:`var<workgroup> rred: array<${o}, ${n}>;`,lines:a}}function yt(n,t,e,r){let o=e==="Add"?(c,d)=>`${c} + ${d}`:(c,d)=>`max(${c}, ${d})`,s=t/32;if(n)return`
var<workgroup> ${r}m: array<f32, ${s}>;
fn ${r}(v: f32, lid: u32) -> f32 {
  let s = subgroup${e}(v);
  if ((lid & 31u) == 0u) { ${r}m[lid >> 5u] = s; }
  workgroupBarrier();
  var r = ${r}m[0];
  for (var i = 1u; i < ${s}u; i++) { r = ${o("r",`${r}m[i]`)}; }
  return r;
}`;let i=t<=64?8:16,a=t/i,f=c=>{let d=c;for(;d.length>1;){let m=[];for(let w=0;w<d.length;w+=2)m.push(w+1<d.length?`(${o(d[w],d[w+1])})`:d[w]);d=m}return d[0]},l=f(Array.from({length:a},(c,d)=>`${r}m[lid + ${d*i}u]`)),u=f(Array.from({length:i},(c,d)=>`${r}m2[${d}u]`));return`
var<workgroup> ${r}m: array<f32, ${t}>;
var<workgroup> ${r}m2: array<f32, ${i}>;
fn ${r}(v: f32, lid: u32) -> f32 {
  ${r}m[lid] = v;
  workgroupBarrier();
  if (lid < ${i}u) { ${r}m2[lid] = ${l}; }
  workgroupBarrier();
  return ${u};
}`}var D="@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32",Lt="if (st[ST_STOP] != 0u) { return; }",xt="if (st[ST_END] != 0u && st[ST_CPOS] >= st[ST_END]) { return; }",V=["x","y","z","w"];function de(n){return n>=4096&&n%8===0?{rw:2,groups:4}:n>=1024&&n%16===0?{rw:4,groups:4}:n>=256&&n%4===0?{rw:1,groups:4}:{rw:1,groups:1}}function he(n){let{rw:t,groups:e}=de(n);return Math.ceil(n/(t*e))}function pe({sg:n,dp4a:t=!1,K:e,N:r,wmode:o,pro:s="none",affine:i=!1,modulate:a=!1,store:f=!1,eps:l="1e-5",bias:u=!1,actv:c="none",res:d="none"}){let m=o==="q8";if(!m&&o!=="f16")throw new Error(`gemv: unknown weight format ${o}`);let w=m?16:8;if(!(e>0)||e%(2*w)!==0)throw new Error(`gemv: a row of ${e} ${o} weights is not a whole number of 32-byte pairs of words`);if(!["none","ln","combine"].includes(s))throw new Error(`gemv: unknown prologue ${s}`);let{rw:y,groups:g}=de(r),p=32*g,b=e/w,x=Math.ceil(b/32),_=w/4,$=h=>b%32!==0&&h===x-1,k=h=>$(h)?`min(lane + ${32*h}u, ${b-1}u)`:`lane + ${32*h}u`,S=h=>`lane + ${32*h}u < ${b}u`,B=C(n,[["ro",s==="combine"?null:"xin","vec4<f32>"],["ro","W","vec4<u32>"],["rw","y","f32"],["ro",a||d==="gate"?"md":null,"vec4<f32>"],["ro",s==="combine"?"part":null,"vec4<f32>"],["rw",f?"aux":null,"vec4<f32>"],["ro","st","u32"]]),P=Array.from({length:y},(h,v)=>v),A=[Lt,"let lane = lid & 31u;",`let row = (wg.x * ${g}u + (lid >> 5u)) * ${y}u;`];for(let h of P)A.push(`let n${h} = min(row + ${h}u, ${r-1}u);`);let q=s==="none"&&x>=4;if(!q){for(let h of P)for(let v=0;v<x;v++)A.push(`let w${h}_${v} = W[p.wo + n${h} * ${b}u + ${k(v)}];`);if(m)for(let h of P)for(let v=0;v<x;v++)A.push(`let s${h}_${v} = bh(2u * p.so + n${h} * ${e/32}u + ((${k(v)}) >> 1u));`)}for(let h of P)u&&A.push(`let bv${h} = bf(p.bo + n${h});`),d!=="none"&&A.push(`let yv${h} = y[p.yo + n${h}];`),d==="gate"&&A.push(`let gv${h} = md[(p.ga + n${h}) >> 2u][(p.ga + n${h}) & 3u];`);let U=[];for(let h=0;h<x;h++)for(let v=0;v<_;v++)U.push({v:`x${h}_${v}`,q:`q${h}_${v}`,i:h});let L=(h,v)=>$(h)?`select(vec4<f32>(0.0), ${v}, ok${h})`:v;for(let h=0;h<x;h++)$(h)&&A.push(`let ok${h} = ${S(h)};`);if(!q)for(let{q:h}of U){let[v,E]=h.slice(1).split("_").map(Number);A.push(`let ${h} = (lane + ${32*v}u) * ${_}u + ${E}u;`)}let M=!n&&s==="ln"&&g===4&&e===4*p;if(s==="none"){if(!q)for(let{v:h,q:v,i:E}of U)A.push(`let ${h} = ${L(E,`xin[(p.xo >> 2u) + ${v}]`)};`)}else if(M){A.push("let rxh = xin[(p.xo >> 2u) + lid];"),A.push("let mean = lnSum(dot(rxh, vec4<f32>(1.0)), lid) / 512.0;"),A.push("let dxh = rxh - mean;"),A.push(`let inv = inverseSqrt(lnSum(dot(dxh, dxh), lid) / 512.0 + ${l});`);let h="dxh * inv";i&&(h=`${h} * bf4(p.lg + 4u * lid) + bf4(p.lb + 4u * lid)`),a&&(h=`(${h}) * (1.0 + md[(p.sc >> 2u) + lid]) + md[(p.sh >> 2u) + lid]`),A.push(`let xhv = ${h};`),A.push("xs[lid] = xhv;"),f&&A.push("if (wg.x == 0u) { aux[lid] = xhv; }"),A.push("workgroupBarrier();");for(let{v,q:E}of U)A.push(`let ${v} = xs[${E}];`)}else if(s==="ln"){for(let{v:h,q:v,i:E}of U)A.push(`let r${h} = ${L(E,`xin[(p.xo >> 2u) + ${v}]`)};`);A.push(`let mean = gsum(${U.map(({v:h})=>`dot(r${h}, vec4<f32>(1.0))`).join(" + ")}, lid) / ${e}.0;`);for(let{v:h,i:v}of U)A.push(`let d${h} = ${L(v,`r${h} - mean`)};`);A.push(`let inv = inverseSqrt(gsum(${U.map(({v:h})=>`dot(d${h}, d${h})`).join(" + ")}, lid) / ${e}.0 + ${l});`);for(let{v:h,q:v,i:E}of U){let F=`d${h} * inv`;i&&(F=`${F} * bf4(p.lg + 4u * ${v}) + bf4(p.lb + 4u * ${v})`),a&&(F=`(${F}) * (1.0 + md[(p.sc >> 2u) + ${v}]) + md[(p.sh >> 2u) + ${v}]`),A.push(`let ${h} = ${L(E,F)};`)}f&&A.push(`if (wg.x == 0u && lid < 32u) {
    ${U.map(({v:h,q:v,i:E})=>$(E)?`if (ok${E}) { aux[${v}] = ${h}; }`:`aux[${v}] = ${h};`).join(`
    `)}
  }`)}else{A.push(`for (var e = lid; e < ${e/4}u; e += ${p}u) {
    let h = e >> 4u;
    var mx = SENT;
    for (var s = 0u; s < ${J}u; s++) { mx = max(mx, part[(h * ${J}u + s) * ${Kt/4}u + 16u].x); }
    var num = vec4<f32>(0.0);
    var den = 0.0;
    for (var s = 0u; s < ${J}u; s++) {
      let at = (h * ${J}u + s) * ${Kt/4}u;
      let ml = part[at + 16u];
      let f = exp(ml.x - mx);
      num += f * part[at + (e & 15u)];
      den += f * ml.y;
    }
    xs[e] = num / den;
  }
  workgroupBarrier();`);for(let{v:h,q:v,i:E}of U)A.push(`let ${h} = ${$(E)?L(E,`xs[min(${v}, ${e/4-1}u)]`):`xs[${v}]`};`)}if(q){for(let h of P)A.push(`var acc${h} = 0.0;`);for(let h=0;h<x;h++){A.push("{");for(let v=0;v<_;v++)A.push(`  let xi${v} = ${L(h,`xin[(p.xo >> 2u) + (lane + ${32*h}u) * ${_}u + ${v}u]`)};`);for(let v of P)A.push(`  let wi${v} = W[p.wo + n${v} * ${b}u + ${k(h)}];`),m?(A.push(`  let si${v} = bh(2u * p.so + n${v} * ${e/32}u + ((${k(h)}) >> 1u));`),A.push(`  acc${v} += si${v} * (${V.map((E,F)=>`dot(i8q(wi${v}.${E}), xi${F})`).join(" + ")});`)):A.push(`  acc${v} += dot(hlo(wi${v}), xi0) + dot(hhi(wi${v}), xi1);`);A.push("}")}}else for(let h of P){let v=[];for(let E=0;E<x;E++)m?v.push(`s${h}_${E} * (${V.map((F,z)=>`dot(i8q(w${h}_${E}.${F}), x${E}_${z})`).join(" + ")})`):v.push(`dot(hlo(w${h}_${E}), x${E}_0) + dot(hhi(w${h}_${E}), x${E}_1)`);A.push(`let acc${h} = ${v.join(`
    + `)};`)}if(!["none","gelu","silu"].includes(c))throw new Error(`gemv: unknown activation ${c}`);if(!["none","add","gate"].includes(d))throw new Error(`gemv: unknown residual ${d}`);let O="";if(n)for(let h of P)A.push(`let tot${h} = subgroupAdd(acc${h});`);else{let h=ce(p,y,"acc","tot");O=h.decl,A.push(...h.lines)}let N=h=>{let v=[`var v = tot${h};`];return u&&v.push(`v += bv${h};`),c!=="none"&&v.push(`v = ${c}(v);`),d==="add"?v.push(`v = yv${h} + v;`):d==="gate"&&v.push(`v = yv${h} + gv${h} * v;`),v.push(`y[p.yo + n${h}] = v;`),`if (lane == ${h}u && row + ${h}u < ${r}u) {
    ${v.join(`
    `)}
  }`};A.push(...P.map(N));let R=s==="ln"&&!M,K=s==="combine"||M;return`${B}
${lt}
${It(t)}
${c==="gelu"?le:""}${c==="silu"?to:""}
${R?fe(n,p):""}
${M?yt(!1,p,"Add","lnSum"):""}
${O}
${K?`var<workgroup> xs: array<vec4<f32>, ${e/4}>;`:""}
@compute @workgroup_size(${p})
fn main(${D}) {
  ${A.join(`
  `)}
}
`}function me({row:n,q:t,wg:e=64,denOnly0:r=!1}){let o=e/8,s=[];for(let a=0;a<8;a++)s.push(`let k${a} = K[kr + ${a}u];`);s.push(`sc = ${Array.from({length:8},(a,f)=>`dot(hlo(k${f}), ${t(2*f)}) + dot(hhi(k${f}), ${t(2*f+1)})`).join(`
        + `)};`);let i=[];for(let a=0;a<8;a++)i.push(`{
      let jv = jb + g + ${o*a}u;
      if (jv < j1) {
        let pv = ps[g + ${o*a}u];
        let v = V[${n("jv")} + c];
        a0 = fma(vec4<f32>(pv), hlo(v), a0);
        a1 = fma(vec4<f32>(pv), hhi(v), a1);
        ls += pv;
      }
    }`);return`
  let g = lid >> 3u;
  let c = lid & 7u;
  var mx = SENT;
  var lt = 0.0;
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  for (var jb = j0; jb < j1; jb += ${e}u) {
    let jk = jb + lid;
    let live = jk < j1;
    var sc = SENT;
    if (live) {
      let kr = ${n("jk")};
      ${s.join(`
      `)}
    }
    let mn = max(mx, bmax(sc, lid));
    let al = exp(mx - mn);
    ps[lid] = select(0.0, exp(sc - mn), live);
    workgroupBarrier();
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var ls = 0.0;
    ${i.join(`
    `)}
    o0 = o0 * al + a0;
    o1 = o1 * al + a1;
    lt = lt * al + ls;
    mx = mn;
    workgroupBarrier();
  }
  red[2u * lid] = o0;
  red[2u * lid + 1u] = o1;
  if (c == 0u) { lsum[g] = lt; }
  workgroupBarrier();
  var o = 0.0;
  var den = 0.0;
  if (lid < 64u) {
    let at = 2u * (lid >> 3u) + ((lid >> 2u) & 1u);
    let comp = lid & 3u;
    for (var gg = 0u; gg < ${o}u; gg++) {
      o += red[16u * gg + at][comp];
    }
    ${r?`if (lid == 0u) { for (var gg = 0u; gg < ${o}u; gg++) { den += lsum[gg]; } }`:`for (var gg = 0u; gg < ${o}u; gg++) { den += lsum[gg]; }`}
  }`}function ro({sg:n,row:t,ql:e,qh:r}){let o=[0,1,2,3,4,5,6,7];if(n){let a=o.map(l=>`{
    let jk = j0 + g + ${32*l}u;
    var d = 0.0;
    if (jk < j1) {
      let r = ${t("jk")};
      d = dot(K[r + 2u * c], ql) + dot(K[r + 2u * c + 1u], qh);
    }
    var s = d + subgroupShuffleXor(d, 1u);
    s += subgroupShuffleXor(s, 2u);
    s += subgroupShuffleXor(s, 4u);
    if (jk < j1) { s${l} = s; }
  }`).join(`
  `),f=o.map(l=>`{
    let jk = j0 + g + ${32*l}u;
    if (jk < j1) {
      let pv = exp(s${l} - mn);
      let r = ${t("jk")};
      o0 = fma(vec4<f32>(pv), V[r + 2u * c], o0);
      o1 = fma(vec4<f32>(pv), V[r + 2u * c + 1u], o1);
      lt += pv;
    }
  }`).join(`
  `);return`
  let g = lid >> 3u;
  let c = lid & 7u;
  let ql = ${e};
  let qh = ${r};
  ${o.map(l=>`var s${l} = SENT;`).join(`
  `)}
  ${a}
  let mn = bmax(max(max(max(s0, s1), max(s2, s3)), max(max(s4, s5), max(s6, s7))), lid);
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var lt = 0.0;
  ${f}
  red[2u * lid] = o0;
  red[2u * lid + 1u] = o1;
  if (c == 0u) { lsum[g] = lt; }
  workgroupBarrier();
  var o = 0.0;
  var den = 0.0;
  if (lid < 64u) {
    let at = 2u * (lid >> 3u) + ((lid >> 2u) & 1u);
    let comp = lid & 3u;
    for (var gg = 0u; gg < 32u; gg++) {
      o += red[16u * gg + at][comp];
      den += lsum[gg];
    }
  }`}let s=o.map(a=>`{
    let jk = j0 + g + ${32*a}u;
    var d = 0.0;
    if (jk < j1) {
      let r = ${t("jk")};
      d = dot(K[r + 2u * c], ql) + dot(K[r + 2u * c + 1u], qh);
    }
    wsc[64u * g + ${8*a}u + c] = d;
  }`).join(`
  `),i=o.map(a=>`{
    let jk = j0 + g + ${32*a}u;
    if (jk < j1) {
      let pv = ps[8u * g + ${a}u];
      let r = ${t("jk")};
      o0 = fma(vec4<f32>(pv), V[r + 2u * c], o0);
      o1 = fma(vec4<f32>(pv), V[r + 2u * c + 1u], o1);
      lt += pv;
    }
  }`).join(`
  `);return`
  let g = lid >> 3u;
  let c = lid & 7u;
  let ql = ${e};
  let qh = ${r};
  ${s}
  workgroupBarrier();
  let kb = 64u * g + 8u * c;
  let my_jk = j0 + g + 32u * c;
  let my_live = my_jk < j1;
  let my_s = select(SENT,
    ((wsc[kb] + wsc[kb + 1u]) + (wsc[kb + 2u] + wsc[kb + 3u])) +
    ((wsc[kb + 4u] + wsc[kb + 5u]) + (wsc[kb + 6u] + wsc[kb + 7u])),
    my_live);
  let mn = bmax(my_s, lid);
  ps[8u * g + c] = select(0.0, exp(my_s - mn), my_live);
  workgroupBarrier();
  var o0 = vec4<f32>(0.0);
  var o1 = vec4<f32>(0.0);
  var lt = 0.0;
  ${i}
  ${[0,1,2,3].map(a=>`wsc[8u * lid + ${a}u] = o0.${V[a]};
  wsc[8u * lid + ${a+4}u] = o1.${V[a]};`).join(`
  `)}
  if (c == 0u) { lsum[g] = lt; }
  workgroupBarrier();
  var o = 0.0;
  var den = 0.0;
  if (lid < 64u) {
    for (var gg = 0u; gg < 32u; gg++) {
      o += wsc[64u * gg + lid];
      den += lsum[gg];
    }
  }`}var we=n=>`
var<workgroup> ps: array<f32, ${n}>;
var<workgroup> red: array<vec4<f32>, ${2*n}>;
var<workgroup> lsum: array<f32, ${n/8}>;`,so=`
var<workgroup> red: array<vec4<f32>, 512>;
var<workgroup> lsum: array<f32, 32>;`,no=`
var<workgroup> wsc: array<f32, 2048>;
var<workgroup> ps: array<f32, 256>;
var<workgroup> lsum: array<f32, 32>;`;function $e({sg:n,theta:t="10000.0",D:e=512}){return`${C(n,[["ro","qkv","vec4<f32>"],["rw","K","vec4<u32>"],["rw","V","vec4<u32>"],["rw","part","f32"],["ro","st","u32"]])}
${bt}
${Ct(t)}
${yt(n,64,"Max","bmax")}
${we(64)}
var<workgroup> qs: array<vec4<f32>, 16>;
fn rot4(x: vec4<f32>, pos: f32, t: u32) -> vec4<f32> {
  return vec4<f32>(rot(x.xy, pos * OMEGA[t]), rot(x.zw, pos * OMEGA[t + 1u]));
}
fn pk(a: vec4<f32>, b: vec4<f32>) -> vec4<u32> {
  return vec4<u32>(pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
}
@compute @workgroup_size(64)
fn main(${D}) {
  ${Lt}
  let h = wg.y;
  let P = st[ST_POS];
  let cs = (P + ${J}u) / ${J}u;
  let j0 = wg.x * cs;
  let j1 = min(P + 1u, j0 + cs);
  // Invocation t < 8 rotates channels 8t .. 8t + 7: the query (scaled by 1 / 8) into qs, and,
  // in the split holding P, the key into the cache, with the value.
  if (lid < 8u) {
    let pos = f32(P);
    let qa = qkv[16u * h + 2u * lid];
    let qb = qkv[16u * h + 2u * lid + 1u];
    qs[2u * lid] = rot4(qa, pos, 4u * lid) * 0.125;
    qs[2u * lid + 1u] = rot4(qb, pos, 4u * lid + 2u) * 0.125;
    if (j0 <= P && P < j1) {
      let at = (p.ko >> 2u) + ${e/8}u * P + 8u * h + lid;
      K[at] = pk(rot4(qkv[${e/4}u + 16u * h + 2u * lid], pos, 4u * lid), rot4(qkv[${e/4}u + 16u * h + 2u * lid + 1u], pos, 4u * lid + 2u));
      V[at] = pk(qkv[${e/2}u + 16u * h + 2u * lid], qkv[${e/2}u + 16u * h + 2u * lid + 1u]);
    }
  }
  workgroupBarrier();
  storageBarrier();
  ${me({row:s=>`(p.ko >> 2u) + ${e/8}u * ${s} + 8u * h`,q:s=>`qs[${s}]`,wg:64,denOnly0:!0}).replace("let mn = max(mx, bmax(sc, lid));",`
    let headId = p.p0 + h;
    let tokenIdx = jk + st[ST_ROWS] + st[ST_FRAME] - P;
    if (live && tokenIdx < min(st[ST_ROWS], 200u) && headId == p.rb) {
      let f = st[ST_FRAME] - st[ST_CPOS];
      part[4096u + f * 200u + tokenIdx] = sc;
    }
    let mn = max(mx, bmax(sc, lid));`)}
  let at = (h * ${J}u + wg.x) * ${Kt}u;
  if (lid < 64u) { part[at + lid] = o; }
  if (lid == 0u) {
    part[at + 64u] = mx;
    part[at + 65u] = den;
  }
}
`}function ge({sg:n,D:t=512}){return`${C(n,[["ro","pq","vec4<f32>"],["ro","K","vec4<u32>"],["ro","V","vec4<u32>"],["rw","att","f32"],["ro","st","u32"]])}
${bt}
${yt(n,64,"Max","bmax")}
${we(64)}
@compute @workgroup_size(64)
fn main(${D}) {
  let m = wg.x;
  if (m >= st[ST_ROWS]) { return; }
  let h = wg.y;
  let j0 = 0u;
  let j1 = st[ST_POS] + m + 1u;
  ${Array.from({length:16},(o,s)=>`let q${s} = pq[${t/4}u * m + 16u * h + ${s}u];`).join(`
  `)}
  ${me({row:o=>`(p.ko >> 2u) + ${t/8}u * ${o} + 8u * h`,q:o=>`q${o}`,wg:64})}
  if (lid < 64u) { att[${t}u * m + 64u * h + lid] = o / den; }
}
`}function ve({sg:n,D:t=512}){let e=C(n,[["ro","q","vec4<f32>"],["ro","K","vec4<f32>"],["ro","V","vec4<f32>"],["rw","att","f32"],["ro","st","u32"]]),r=o=>`(p.ko >> 2u) + ${t/4}u * (${o} & ${Et-1}u) + 16u * h`;return`${e}
${yt(n,256,"Max","bmax")}
${n?so:no}
@compute @workgroup_size(256)
fn main(${D}) {
  ${xt}
  let m = wg.x;
  let h = wg.y;
  let P = 16u * st[ST_CPOS] + m;
  let j0 = max(P, 249u) - 249u;
  let j1 = P + 1u;
  ${ro({sg:n,row:r,ql:`q[${t/4}u * m + 16u * h + 2u * (lid & 7u)]`,qh:`q[${t/4}u * m + 16u * h + 2u * (lid & 7u) + 1u]`})}
  if (lid < 64u) { att[${t}u * m + 64u * h + lid] = o / den; }
}
`}var io=`
fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn gauss(seed: u32, f: u32, i: u32) -> f32 {
  let a = pcg(seed ^ pcg(32u * f + i));
  let b = pcg(a ^ 0x9E3779B9u);
  let u1 = (f32(a >> 8u) + 0.5) / 16777216.0;
  let u2 = f32(b >> 8u) / 16777216.0;
  let t = 6.283185307179586 * u2;
  // cos(t) for t in [0, 2 pi), taken as -cos(t - pi) to stay in the range GPUs keep accurate.
  let r = fma(-1.0, -8.742278e-8, t - 3.1415927410125732);
  return sqrt(-2.0 * log(u1)) * -cos(r);
}`;function be({F:n=512}={}){let t=n%256!==0;return`${C(!1,[["rw","cur","vec4<f32>"],["ro","W","vec4<u32>"],["rw","hf","f32"],["ro","st","u32"]])}
${lt}
${bt}
${io}
var<workgroup> zs: array<vec4<f32>, 8>;
@compute @workgroup_size(256)
fn main(${D}) {
  ${Lt}
  if (lid < 8u) {
    let sd = st[ST_SEED];
    let f = st[ST_FRAME];
    let z = vec4<f32>(gauss(sd, f, 4u * lid), gauss(sd, f, 4u * lid + 1u), gauss(sd, f, 4u * lid + 2u), gauss(sd, f, 4u * lid + 3u))
      * bitcast<f32>(st[ST_SCALE]);
    zs[lid] = z;
    if (wg.x == 0u) { cur[lid] = z; }
  }
  let n = ${t?`min(256u * wg.x + lid, ${n-1}u)`:"256u * wg.x + lid"};
  let w0 = W[p.wo + 4u * n];
  let w1 = W[p.wo + 4u * n + 1u];
  let w2 = W[p.wo + 4u * n + 2u];
  let w3 = W[p.wo + 4u * n + 3u];
  let b = bf(p.bo + n);
  workgroupBarrier();
  ${t?`if (256u * wg.x + lid >= ${n}u) { return; }
  `:""}hf[n] = b + dot(hlo(w0), zs[0]) + dot(hhi(w0), zs[1]) + dot(hlo(w1), zs[2]) + dot(hhi(w1), zs[3])
    + dot(hlo(w2), zs[4]) + dot(hhi(w2), zs[5]) + dot(hlo(w3), zs[6]) + dot(hhi(w3), zs[7]);
}
`}function ye({sg:n,D:t=512,F:e=512,noise:r=!0}){if(e%32!==0||e>512)throw new Error(`finish: a flow net of ${e} is not a multiple of 32 up to 512`);if(t%64!==0||t>512)throw new Error(`finish: a model of ${t} is not a multiple of 64 up to 512`);let o=e/4,s=e/8,i=Math.ceil(s/32),a=p=>s%32!==0&&p===i-1,f=p=>a(p)?`min(lane + ${32*p}u, ${s-1}u)`:`lane + ${32*p}u`,l=(p,b)=>a(p)?`select(vec4<f32>(0.0), hfn[min((lane + ${32*p}u) * 2u${b}, ${o-1}u)], lane + ${32*p}u < ${s}u)`:`hfn[(lane + ${32*p}u) * 2u${b}]`,u=C(n,[["ro","cur","f32"],["ro","tout","vec2<f32>"],["ro","W","vec4<u32>"],["ro","hf","vec4<f32>"],["ro","md","vec4<f32>"],["rw","x","f32"],["rw","lats","vec4<f32>"],["rw","st","u32"]]),c=Array.from({length:i},(p,b)=>b),d=p=>c.map(b=>`dot(hlo(w${p}_${b}), ${l(b,"")}) + dot(hhi(w${p}_${b}), ${l(b," + 1u")})`).join(" + "),m=Array.from({length:Math.ceil(t/256)},(p,b)=>b),w=p=>`bf(p.ga + ${p}) + ${[0,1,2,3].map(b=>`dot(hlo(W[p.wo + 4u * ${p} + ${b}u]), c${2*b}) + dot(hhi(W[p.wo + 4u * ${p} + ${b}u]), c${2*b+1})`).join(`
    + `)}`,y=n?null:ce(256,4,"fa","ft"),g=n?[0,1,2,3].map(p=>`let ft${p} = subgroupAdd(fa${p});`).join(`
  `):y.lines.join(`
  `);return`${u}
${lt}
${bt}
${yt(n,256,"Add","wsum")}
${y?y.decl:""}
var<workgroup> hfn: array<vec4<f32>, ${o}>;
var<workgroup> curs: array<f32, 32>;
var<workgroup> flag: u32;
@compute @workgroup_size(256)
fn main(${D}) {
  // st is read-write here, so the stop flag reaches every invocation through workgroup memory.
  let f = st[ST_FRAME];
  if (lid == 0u) { flag = st[ST_STOP]; }
  if (workgroupUniformLoad(&flag) != 0u) { return; }
  // 1. LayerNorm + adaLN modulation of HF[0..${e-1}] once across invocations 0..${o-1}.
  var hx = vec4<f32>(0.0);
  if (lid < ${o}u) { hx = hf[lid]; }
  let mean = wsum(select(0.0, dot(hx, vec4<f32>(1.0)), lid < ${o}u), lid) / ${e}.0;
  ${n?"workgroupBarrier();":""}
  let hd = hx - mean;
  let inv = inverseSqrt(wsum(select(0.0, dot(hd, hd), lid < ${o}u), lid) / ${e}.0 + 1e-6);
  if (lid < ${o}u) {
    hfn[lid] = (hd * inv) * (1.0 + md[(p.sc >> 2u) + lid]) + md[(p.sh >> 2u) + lid];
  }
  workgroupBarrier();
  // 2. Final [32][${e}] f16 GEMV across 8 groups of 32 invocations (4 rows per group)${r?", + noise":""}.
  let lane = lid & 31u;
  let fr0 = (lid >> 5u) * 4u;
  ${[0,1,2,3].flatMap(p=>c.map(b=>`let w${p}_${b} = W[p.so + (fr0 + ${p}u) * ${s}u + ${f(b)}];`)).join(`
  `)}
  ${[0,1,2,3].map(p=>`let fa${p} = ${d(p)};`).join(`
  `)}
  ${g}
  ${[0,1,2,3].map(p=>`if (lane == ${p}u) { curs[fr0 + ${p}u] = ${r?`cur[fr0 + ${p}u] + `:""}ft${p} + bf(p.bo + fr0 + ${p}u); }`).join(`
  `)}
  workgroupBarrier();
  // 3. Store latent, compute next input row X = input_linear(latent) + cond, EOS logit, state.
  ${Array.from({length:8},(p,b)=>`let c${b} = vec4<f32>(curs[${4*b}u], curs[${4*b+1}u], curs[${4*b+2}u], curs[${4*b+3}u]);`).join(`
  `)}
  if (lid < 8u) { lats[8u * f + lid] = vec4<f32>(curs[4u * lid], curs[4u * lid + 1u], curs[4u * lid + 2u], curs[4u * lid + 3u]); }
  ${m.map(p=>`let n${p} = ${p?`lid + ${256*p}u`:"lid"};`).join(`
  `)}
  ${m.map(p=>256*(p+1)<=t?`x[n${p}] = ${w(`n${p}`)};`:`if (n${p} < ${t}u) { x[n${p}] = ${w(`n${p}`)}; }`).join(`
  `)}
  ${t===512?`let t = tout[lid];
  let logit = wsum(t.x * bf(p.lg + 2u * lid) + t.y * bf(p.lg + 2u * lid + 1u), lid) + bf(p.lb);`:`let t = tout[min(lid, ${t/2-1}u)];
  let le = select(0.0, t.x * bf(p.lg + 2u * lid) + t.y * bf(p.lg + 2u * lid + 1u), lid < ${t/2}u);
  let logit = wsum(le, lid) + bf(p.lb);`}
  if (lid == 0u) {
    let nf = f + 1u;
    var ne = st[ST_END];
    if (ne == 0u && logit > bitcast<f32>(p.a0)) {
      ne = nf + st[ST_AFTER];
      st[ST_END] = ne;
    }
    st[ST_FRAME] = nf;
    st[ST_POS] = st[ST_POS] + 1u;
    if ((ne != 0u && nf >= ne) || nf >= st[ST_LIMIT]) { st[ST_STOP] = 1u; }
  }
}
`}function Mt({sg:n,gate:t=!1,D:e=512}){if(e%128!==0)throw new Error(`layerNorm: a row of ${e} is not a multiple of 128`);let r=C(n,[["ro","xin","vec4<f32>"],["ro","W","vec4<u32>"],["rw","dst","vec4<f32>"],["ro","st","u32"]]),o=Array.from({length:e/128},(s,i)=>i);return`${r}
${lt}
${fe(n,32)}
@compute @workgroup_size(32)
fn main(${D}) {
  ${t?xt:""}
  let m = wg.x;
  let b = (p.ab >> 2u) + ${e/4}u * m;
  ${o.map(s=>`let x${s} = xin[b + lid + ${32*s}u];`).join(`
  `)}
  let mean = gsum(${o.map(s=>`dot(x${s}, vec4<f32>(1.0))`).join(" + ")}, lid) / ${e}.0;
  ${o.map(s=>`let d${s} = x${s} - mean;`).join(`
  `)}
  let inv = inverseSqrt(gsum(${o.map(s=>`dot(d${s}, d${s})`).join(" + ")}, lid) / ${e}.0 + 1e-5);
  ${o.map(s=>`dst[${e/4}u * m + lid + ${32*s}u] = d${s} * inv * bf4(p.lg + 4u * (lid + ${32*s}u)) + bf4(p.lb + 4u * (lid + ${32*s}u));`).join(`
  `)}
}
`}function xe({theta:n="10000.0",D:t=512}={}){return`${C(!1,[["ro","qkv","vec2<f32>"],["rw","pq","vec2<f32>"],["rw","kc","u32"],["rw","vc","u32"],["ro","st","u32"]])}
${Ct(n)}
@compute @workgroup_size(${t/2})
fn main(${D}) {
  let m = wg.x;
  if (m >= st[ST_ROWS]) { return; }
  let P = st[ST_POS] + m;
  let a = f32(P) * OMEGA[lid & 31u];
  let i = ${3*t/2}u * m + lid;
  pq[${t/2}u * m + lid] = rot(qkv[i], a) * 0.125;
  let at = p.ko + ${t/2}u * P + lid;
  kc[at] = pack2x16float(rot(qkv[i + ${t/2}u], a));
  vc[at] = pack2x16float(qkv[i + ${t}u]);
}
`}function _e({D:n=512}={}){return`${C(!1,[["ro","qkv","vec2<f32>"],["rw","q","vec2<f32>"],["rw","kr","vec2<f32>"],["rw","vr","vec2<f32>"],["ro","st","u32"]])}
${Ct("10000.0")}
@compute @workgroup_size(${n/2})
fn main(${D}) {
  ${xt}
  let m = wg.x;
  if (m >= p.M) { return; }
  let P = 16u * st[ST_CPOS] + m;
  let a = f32(P) * OMEGA[lid & 31u];
  let i = ${3*n/2}u * m + lid;
  q[${n/2}u * m + lid] = rot(qkv[i], a) * 0.125;
  let at = (p.ko >> 1u) + ${n/2}u * (P & ${Et-1}u) + lid;
  kr[at] = rot(qkv[i + ${n/2}u], a);
  vr[at] = qkv[i + ${n}u];
}
`}function ke(){return`${C(!1,[["rw","st","u32"]])}
@compute @workgroup_size(1)
fn main() {
  st[ST_POS] = st[ST_POS] + st[ST_ROWS];
}
`}function Se(){return`${C(!1,[["ro","lats","vec4<f32>"],["ro","W","vec4<u32>"],["rw","tr","f32"],["ro","st","u32"]])}
${lt}
${bt}
var<workgroup> lat: array<vec4<f32>, 16>;
@compute @workgroup_size(256)
fn main(${D}) {
  ${xt}
  let row = wg.x >> 1u;
  if (row >= p.M) { return; }
  let f = st[ST_CPOS] + (row >> 4u);
  let j = row & 15u;
  // lat[0..8): frame f, lat[8..16): frame f - 1 (zeros at the chunk's first frame).
  if (lid < 16u) {
    let i = lid & 7u;
    var v = vec4<f32>(0.0);
    if (lid < 8u) { v = lats[8u * f + i] * bf4(p.lg + 4u * i) + bf4(p.lb + 4u * i); }
    else if (f > 0u) { v = lats[8u * (f - 1u) + i] * bf4(p.lg + 4u * i) + bf4(p.lb + 4u * i); }
    lat[lid] = v;
  }
  let c = 256u * (wg.x & 1u) + lid;
  ${[0,1,2,3].map(t=>`let w${t} = W[p.wo + 4u * c + ${t}u];`).join(`
  `)}
  let u0 = bf(p.bo + 32u * c + j);
  let u1 = bf(p.bo + 32u * c + j + 16u);
  workgroupBarrier();
  var pf = 0.0;
  var pp = 0.0;
  ${[0,1,2,3].map(t=>`pf += dot(hlo(w${t}), lat[${2*t}]) + dot(hhi(w${t}), lat[${2*t+1}]);
  pp += dot(hlo(w${t}), lat[${8+2*t}]) + dot(hhi(w${t}), lat[${9+2*t}]);`).join(`
  `)}
  tr[p.yb + 512u * row + c] = select(pf * u0, pf * u0 + pp * u1, f > 0u);
}
`}function Ae(n,t){if(n.length>8)throw new Error(`shift: ${n.length} stages, more than 8 storage bindings`);let e=C(!1,n.map((o,s)=>["rw",`b${s}`,"f32"])),r=n.map((o,s)=>`if (e < ${o.ctx*o.ch}u) { b${s}[e] = b${s}[${o.rate*t*o.ch}u + e]; }`);return`${e}
@compute @workgroup_size(256)
fn main(${D}) {
  let e = 256u * wg.x + lid;
  ${r.join(`
  `)}
}
`}var ae=new Map;function Pt({K:n,N:t,wmode:e="f16",dp4a:r=!1,tile:o="auto",phases:s=1,eluA:i=!1,eluY:a=!1,bias:f=!1,act:l="none",res:u="none",rowsFromState:c=!1,gate:d=!1}){if(e!=="q8"&&e!=="f16")throw new Error(`gemm: unknown weight format ${e}`);let m=e==="q8"?32:16;if(!(n>0)||n%m!==0)throw new Error(`gemm: K = ${n} is not a multiple of ${m}`);if(!["none","gelu"].includes(l))throw new Error(`gemm: unknown activation ${l}`);if(!["none","add","addy","ls"].includes(u))throw new Error(`gemm: unknown residual ${u}`);let w=o==="auto"?t<=4?"thin":t<=32?"32x32":"64x64":o;if(!["thin","64x64","32x32","32x16","16x16"].includes(w))throw new Error(`gemm: unknown tile ${w}`);let y=JSON.stringify([n,t,e,r,w,s,i,a,f,l,u,c,d]),g=ae.get(y);return g===void 0&&(g=ao({K:n,N:t,q8:e==="q8",dp4a:r,tile:w,phases:s,eluA:i,eluY:a,bias:f,act:l,res:u,rowsFromState:c,gate:d}),ae.set(y,g)),g}function qt(n){return n==="16x16"?[16,16]:n==="32x16"?[32,16]:n==="32x32"?[32,32]:[64,64]}function ao(n){let{K:t,N:e,q8:r,dp4a:o,tile:s,phases:i,eluA:a,eluY:f,bias:l,act:u,res:c,rowsFromState:d,gate:m}=n,w=e%4===0,y=C(!1,[["ro","A","vec4<f32>"],["ro","W","vec4<u32>"],["rw","Y",w?"vec4<f32>":"f32"],["ro",c==="add"?"rsd":null,w?"vec4<f32>":"f32"],["ro","st","u32"]]),g=`
const K = ${t}u;
const N = ${e}u;
fn ldA(m: u32, k: u32, M: u32) -> vec4<f32> {
  if (m >= M || k >= K) { return vec4<f32>(0.0); }
  return ${a?"elu4(":""}A[(p.ab >> 2u) + m * (p.arow >> 2u) + (k >> 2u)]${a?")":""};
}
${r?`fn ldW(n: u32, k: u32, ph: u32) -> vec4<u32> {
  if (n >= N || k >= K) { return vec4<u32>(0u); }
  return W[p.wo + n * ${t/16}u + (k >> 4u)];
}
fn ldS(n: u32, k: u32) -> f32 {
  if (n >= N || k >= K) { return 0.0; }
  return bh(2u * p.so + n * ${t/32}u + (k >> 5u));
}`:`fn ldW(n: u32, k: u32, ph: u32) -> vec4<u32> {
  if (n >= N || k >= K) { return vec4<u32>(0u); }
  return W[p.wo + ph * p.wph + n * ${t/8}u + (k >> 3u)];
}`}`,p={"64x64":[64,64,256],"32x32":[32,32,128],"32x16":[32,16,128],"16x16":[16,16,64]},b,x,_,$,k;if(s==="thin")b=256,x=256,k=64,_=lo(n),$="thin(lid, m0, wg.z, M);";else{let[S,j,B]=p[s];b=8*(S+j),x=B,k=S,_=fo(S,j,B,n),$=`tiled(lid, m0, ${j}u * wg.x, wg.z, M);`}return`${y}
${lt}
${It(o)}
${u==="gelu"?le:""}
${a||f?eo:""}
${g}
${uo(n,w)}
var<workgroup> sm: array<vec4<f32>, ${b}>;
${_}
@compute @workgroup_size(${x})
fn main(${D}) {
  ${m?xt:""}
  let M = ${d?"st[ST_ROWS]":"p.M"};
  let m0 = ${k}u * wg.y;
  if (m0 >= M) { return; }
  ${$}
}
`}function uo({N:n,bias:t,act:e,eluY:r=!1,res:o,phases:s},i){let a=s;if(i){let u=["if (n >= N) { return; }","let o = (p.yb + ro * N + n) >> 2u;"];return u.push(`var v = acc${t?" + bf4(p.bo + n)":""};`),e==="gelu"&&u.push("v = vec4<f32>(gelu(v.x), gelu(v.y), gelu(v.z), gelu(v.w));"),o==="none"?u.push(`Y[o] = ${r?"elu4(v)":"v"};`):o==="add"?u.push(`Y[o] = ${r?"elu4(":""}v + rsd[(p.rb + ro * N + n) >> 2u]${r?")":""};`):o==="addy"?u.push(`Y[o] = ${r?"elu4(":""}Y[o] + v${r?")":""};`):u.push(`Y[o] = ${r?"elu4(":""}Y[o] + bf4(p.lso + n) * v${r?")":""};`),`fn put(m: u32, ph: u32, n: u32, acc: vec4<f32>) {
  let ro = m * ${a}u + ph;
  ${u.join(`
  `)}
}`}let f=(u,c)=>{let d=`n + ${c}u`,m=[`var ${u} = acc.${V[c]};`];return t&&m.push(`${u} += bf(p.bo + ${d});`),e==="gelu"&&m.push(`${u} = gelu(${u});`),m},l=[];for(let u=0;u<4;u++){let c=[...f("v",u),`let o = p.yb + ro * N + n + ${u}u;`];o==="none"?c.push("Y[o] = v;"):o==="add"?c.push(`Y[o] = v + rsd[p.rb + ro * N + n + ${u}u];`):o==="addy"?c.push("Y[o] = Y[o] + v;"):c.push(`Y[o] = Y[o] + bf(p.lso + n + ${u}u) * v;`),l.push(`if (n + ${u}u < N) {
    ${c.join(`
    `)}
  }`)}return`fn put(m: u32, ph: u32, n: u32, acc: vec4<f32>) {
  let ro = m * ${a}u + ph;
  ${l.join(`
  `)}
}`}function lo({N:n,q8:t}){let e=t?16:8,r=Array.from({length:n},(s,i)=>i),o=s=>t?`ldS(${s}u, ${e}u * w) * (${V.map((i,a)=>`dot(i8q(x${s}.${i}), a${a})`).join(" + ")})`:`dot(hlo(x${s}), a0) + dot(hhi(x${s}), a1)`;return`fn thin(lid: u32, m0: u32, ph: u32, M: u32) {
  let m = m0 + (lid >> 2u);
  var acc = vec4<f32>(0.0);
  for (var w = lid & 3u; w < K / ${e}u; w += 4u) {
    ${Array.from({length:e/4},(s,i)=>`let a${i} = ldA(m, ${e}u * w + ${4*i}u, M);`).join(`
    `)}
    ${r.map(s=>`let x${s} = ldW(${s}u, ${e}u * w, ph);`).join(`
    `)}
    acc += vec4<f32>(${[0,1,2,3].map(s=>s<n?o(s):"0.0").join(`,
      `)});
  }
  sm[lid] = acc;
  workgroupBarrier();
  if (lid < 64u && m0 + lid < M) {
    put(m0 + lid, ph, 0u, sm[4u * lid] + sm[4u * lid + 1u] + sm[4u * lid + 2u] + sm[4u * lid + 3u]);
  }
}`}function fo(n,t,e,{K:r,q8:o}){let s=[0,1,2,3],i=[0,1,2,3,4,5,6,7],a=t/4,f=e/a,l=n/f,u=e/8,c=8*n,d=t*(o?2:4),m=d<e,w=Math.min(a,8)-1,y=Math.log2(a),g=Array.from({length:l},(S,j)=>j),p=S=>m?[`if (lid < ${d}u) {`,...S.map(j=>`  ${j}`),"}"]:S,b=S=>p(o?[`rw = ldW(n0 + wc, ${S} + 16u * wh, ph);`,`rs = ldS(n0 + wc, ${S});`]:[`rw = ldW(n0 + wc, ${S} + 8u * wh, ph);`]),x=S=>[`ra0 = ldA(m0 + ar, ${S} + 4u * aq, M);`,`ra1 = ldA(m0 + ar + ${u}u, ${S} + 4u * aq, M);`,...b(S)],_=p(o?s.map(S=>`sm[wt + ((4u * wh + ${S}u) ^ wsw)] = i8q(rw.${V[S]}) * rs;`):["sm[wt + ((2u * wh) ^ wsw)] = hlo(rw);","sm[wt + ((2u * wh + 1u) ^ wsw)] = hhi(rw);"]),$=a>8?"(tx & 7u)":"tx",k=S=>["{",`  let pw = ${S}u ^ ${$};`,...s.map(j=>`  let w${j} = sm[wb + ${8*j}u + pw];`),...s.map(j=>`  let t${j} = vec4<f32>(w0.${V[j]}, w1.${V[j]}, w2.${V[j]}, w3.${V[j]});`),...g.flatMap(j=>[`  let a${j} = sm[ab + ${8*f*j+S}u];`,`  c${j} = fma(vec4<f32>(a${j}.x), t0, fma(vec4<f32>(a${j}.y), t1, fma(vec4<f32>(a${j}.z), t2, fma(vec4<f32>(a${j}.w), t3, c${j}))));`]),"}"];return`fn tiled(lid: u32, m0: u32, n0: u32, ph: u32, M: u32) {
  let tx = lid & ${a-1}u;
  let ty = lid >> ${y}u;
  let wb = ${c}u + 32u * tx;
  let ab = 8u * ty;
  let ar = lid >> 3u;
  let aq = lid & 7u;
  let wc = ${m?`(lid >> ${o?1:2}u) & ${t-1}u`:`lid >> ${o?1:2}u`};
  let wh = lid & ${o?1:3}u;
  let wt = ${c}u + 8u * wc;
  let wsw = (wc >> 2u) & ${w}u;
  ${g.map(S=>`var c${S} = vec4<f32>(0.0);`).join(`
  `)}
  var ra0 = vec4<f32>(0.0);
  var ra1 = vec4<f32>(0.0);
  var rw = vec4<u32>(0u);
  ${o?"var rs = 0.0;":""}
  ${x("0u").join(`
  `)}
  ${r===32?`sm[8u * ar + aq] = ra0;
  sm[8u * ar + ${8*u}u + aq] = ra1;
  ${_.join(`
  `)}
  workgroupBarrier();
  ${i.flatMap(k).join(`
  `)}`:`for (var k0 = 0u; k0 < K; k0 += 32u) {
    workgroupBarrier();
    sm[8u * ar + aq] = ra0;
    sm[8u * ar + ${8*u}u + aq] = ra1;
    ${_.join(`
    `)}
    workgroupBarrier();
    if (k0 + 32u < K) {
      ${x("k0 + 32u").join(`
      `)}
    }
    ${i.flatMap(k).join(`
    `)}
  }`}
  ${g.map(S=>`if (ty + ${f*S}u < M - m0) { put(m0 + ty + ${f*S}u, ph, n0 + 4u * tx, c${S}); }`).join(`
  `)}
}`}var _t=256,ft=class{constructor(t){this.device=t,this.layouts=new Map,this.kinds=new Map,this.pipes=new Map,this.lists=new Map}layout(t,e){let r=this.kinds.get(t);if(r!==void 0&&r!==e.join())throw new Error(`bind group layout '${t}' asked for as [${e}] after [${r}]`);return this.kinds.set(t,e.join()),this.layouts.has(t)||this.layouts.set(t,this.device.createBindGroupLayout({label:t,entries:[...e.map((o,s)=>({binding:s,visibility:GPUShaderStage.COMPUTE,buffer:{type:o==="ro"?"read-only-storage":"storage"}})),{binding:e.length,visibility:GPUShaderStage.COMPUTE,buffer:{type:"uniform"}}]})),t}pipe(t,e,r){if(!this.pipes.has(t)){let{device:o}=this;this.pipes.set(t,{layout:e,promise:o.createComputePipelineAsync({label:t,layout:o.createPipelineLayout({bindGroupLayouts:[this.layouts.get(e)]}),compute:{module:o.createShaderModule({code:r,label:t}),entryPoint:"main"}})})}return t}add(t,e,r,o,s){for(let i of Object.keys(o))if(!vt.includes(i))throw new Error(`${e}: no uniform field ${i}`);this.lists.has(t)||this.lists.set(t,[]),this.lists.get(t).push({key:e,groups:r,params:o,bind:s})}async build(){let{device:t}=this,e=new Map,r=await Promise.all([...this.pipes].map(async([l,u])=>[l,{pipeline:await u.promise,layout:u.layout}]));for(let[l,u]of r)e.set(l,u);let o=[...this.lists.values()].flat(),s=t.createBuffer({label:"params",size:Math.max(_t,o.length*_t),usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST}),i=new Uint32Array(o.length*(_t/4));o.forEach((l,u)=>vt.forEach((c,d)=>{i[u*(_t/4)+d]=l.params[c]??0})),t.queue.writeBuffer(s,0,i);let a={},f=0;for(let[l,u]of this.lists)a[l]=u.map(c=>{let{pipeline:d,layout:m}=e.get(c.key),w=t.createBindGroup({label:c.key,layout:this.layouts.get(m),entries:[...c.bind.map((g,p)=>({binding:p,resource:{buffer:g}})),{binding:c.bind.length,resource:{buffer:s,offset:f*_t,size:ue}}]});f++;let y=typeof c.groups=="function"?null:c.groups;return{pipeline:d,bg:w,fn:y?null:c.groups,x:y?.[0],y:y?.[1]??1,z:y?.[2]??1}});return a}};function kt(n,t,e=1,r=0){let o=null;for(let s=0;s<e;s++)for(let i=0;i<t.length;i++){let a=t[i];if(a.pipeline!==o&&(n.setPipeline(a.pipeline),o=a.pipeline),n.setBindGroup(0,a.bg),a.fn){let[f,l=1,u=1]=a.fn(r);n.dispatchWorkgroups(f,l,u)}else n.dispatchWorkgroups(a.x,a.y,a.z)}}var ct=1288,Bt=1024,H=224,je=n=>new Uint32Array(new Float32Array([n]).buffer)[0],dt=class{constructor(t,e,r,o){this.device=t,this.w=e,this.W=r,this.o=o;let s=o.flowLm;this.layers=s.num_layers;let i=this.D=s.d_model;this.H=s.num_heads;let a=this.FF_DIM=s.dim_feedforward,f=this.F=s.flow_dim;this.noise=(s.flow_type??"lsd")!=="drifting";let l=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,u=(c,d)=>t.createBuffer({size:Math.max(16,c*4),usage:l,label:d});this.st=u(ut,"state"),this.X=u(i,"x"),this.QKV=u(3*i,"qkv"),this.FF=u(a,"ff"),this.PART=u(5696,"part"),this.TOUT=u(i,"tout"),this.YA=u(f,"ya"),this.ADA=u(e.flow.ada.rows,"ada"),this.CUR=u(32,"cur"),this.HF=u(f,"hf"),this.TF=u(f,"tf"),this.KC=u(this.layers*ct*i/2,"kc"),this.VC=u(this.layers*ct*i/2,"vc"),this.LATS=u(Bt*32,"lats"),this.ROWS=u(H*i,"prompt-rows"),this.PH=u(H*i,"prompt-h"),this.PQKV=u(H*3*i,"prompt-qkv"),this.PQ=u(H*i,"prompt-q"),this.PATT=u(H*i,"prompt-att"),this.PFF=u(H*a,"prompt-ff"),this.DR=u(4096,"dummy-ro"),this.DW=u(4096,"dummy-rw")}layerBytes(){return ct*this.D*2}addLists(t){let{w:e,W:r,st:o,X:s,QKV:i,FF:a,PART:f,TOUT:l,YA:u,ADA:c,CUR:d,HF:m,TF:w,KC:y,VC:g,DR:p,DW:b}=this,{D:x,H:_,F:$}=this,k=this.FF_DIM,S=this.o.subgroups,j=!!this.o.dp4a,B={gemv:t.layout("gemv",["ro","ro","rw","ro","ro","rw","ro"]),attn:t.layout("attn",["ro","rw","rw","rw","ro"]),inproj:t.layout("inproj",["rw","ro","rw","ro"]),finish:t.layout("finish",["ro","ro","ro","ro","ro","rw","rw","rw"]),ln:t.layout("ln",["ro","ro","rw","ro"]),gemm:t.layout("gemm",["ro","ro","rw","ro","ro"]),rope:t.layout("rope",["ro","rw","rw","rw","ro"]),pattn:t.layout("pattn",["ro","ro","ro","rw","ro"]),padv:t.layout("padv",["rw"])},P=T=>[he(T)],A=ct*this.D/2,q=(T,W)=>t.pipe(`lm-${T}`,B.gemv,pe({sg:S,dp4a:j,...W})),U=q("qkv",{K:x,N:3*x,wmode:"q8",pro:"ln",affine:!0}),L=q("out",{K:x,N:x,wmode:"q8",pro:"combine",res:"add"}),M=q("fc1",{K:x,N:k,wmode:"q8",pro:"ln",affine:!0,actv:"gelu"}),O=q("fc2",{K:k,N:x,wmode:"q8",res:"add"}),N=q("cond",{K:x,N:$,wmode:"f16",pro:"ln",affine:!0,store:!0,bias:!0,actv:"silu"}),R=q("ada",{K:$,N:e.flow.ada.rows,wmode:"f16",bias:!0}),K=q("b1",{K:$,N:$,wmode:"f16",pro:"ln",affine:!0,modulate:!0,eps:"1e-6",bias:!0,actv:"silu"}),h=q("b2",{K:$,N:$,wmode:"f16",bias:!0,res:"gate"}),v=t.pipe("lm-attn",B.attn,$e({sg:S,D:x})),E=t.pipe("lm-in",B.inproj,be({F:$})),F=t.pipe("lm-finish",B.finish,ye({sg:S,D:x,F:$,noise:this.noise})),z=(T,W,{md:gt=p,part:Nt=p,aux:Rt=b}={})=>[T,r,W,gt,Nt,Rt,o];e.layers.forEach((T,W)=>{t.add("step",U,P(3*x),{wo:T.qkv.wo,so:T.qkv.so,lg:T.n1w,lb:T.n1b},z(s,i)),t.add("step",v,[J,_],{ko:W*A,p0:W*_,rb:this.o.flowLm.selected},[i,y,g,f,o]),t.add("step",L,P(x),{wo:T.out.wo,so:T.out.so},z(p,s,{part:f})),t.add("step",M,P(k),{wo:T.fc1.wo,so:T.fc1.so,lg:T.n2w,lb:T.n2b},z(s,a)),t.add("step",O,P(x),{wo:T.fc2.wo,so:T.fc2.so},z(a,s))}),t.add("step",N,P($),{wo:e.flow.cond.wo,bo:e.flow.cond.bo,lg:e.top.outNormW,lb:e.top.outNormB},z(s,u,{aux:l})),t.add("step",R,P(e.flow.ada.rows),{wo:e.flow.ada.wo,bo:e.flow.ada.bo},z(u,c)),t.add("step",E,[Math.ceil($/256)],{wo:e.flow.inproj.wo,bo:e.flow.inproj.bo},[d,r,m,o]),e.flow.blocks.forEach((T,W)=>{t.add("step",K,P($),{wo:T.fc1.wo,bo:T.fc1.bo,lg:T.lw,lb:T.lb,sh:W*3*$,sc:W*3*$+$},z(m,w,{md:c})),t.add("step",h,P($),{wo:T.fc2.wo,bo:T.fc2.bo,ga:W*3*$+2*$},z(w,m,{md:c}))});let rt=e.flow.blocks.length*3*$;t.add("step",F,[1],{wo:e.top.inLinear.wo,so:e.flow.final.wo,bo:e.flow.final.bo,lg:e.top.eosW,lb:e.top.eosB,sh:rt,sc:rt+$,ga:e.top.cond,a0:je(this.o.eosThreshold)},[d,l,r,m,c,s,this.LATS,o]);let{ROWS:st,PH:Z,PQKV:St,PQ:pt,PATT:mt,PFF:tt}=this,wt=t.pipe("lm-pln",B.ln,Mt({sg:S,D:x})),nt=(T,W)=>t.pipe(`lm-p${T}`,B.gemm,Pt({wmode:"q8",dp4a:j,rowsFromState:!0,...W})),$t=nt("qkv",{K:x,N:3*x,tile:this.o.projectedText?"16x16":"32x32"}),At=nt("out",{K:x,N:x,tile:this.o.projectedText?"16x16":"32x16",res:"addy"}),I=nt("fc1",{K:x,N:k,tile:this.o.projectedText?"16x16":"32x32",act:"gelu"}),Wt=nt("fc2",{K:k,N:x,tile:this.o.projectedText?"16x16":"32x16",res:"addy"}),it=t.pipe("lm-prope",B.rope,xe({D:x})),ze=t.pipe("lm-pattn",B.pattn,ge({sg:S,D:x})),Ge=t.pipe("lm-padv",B.padv,ke()),Tt=(T,W)=>{let[gt,Nt]=qt(W);return Rt=>[Math.ceil(T/Nt),Math.ceil(Rt/gt)]},Ot=T=>[T];e.layers.forEach((T,W)=>{t.add("prompt",wt,Ot,{lg:T.n1w,lb:T.n1b},[st,r,Z,o]),t.add("prompt",$t,Tt(3*x,this.o.projectedText?"16x16":"32x32"),{arow:x,wo:T.qkv.wo,so:T.qkv.so},[Z,r,St,p,o]),t.add("prompt",it,Ot,{ko:W*A},[St,pt,y,g,o]),!(this.o.projectedText&&W===this.layers-1)&&(t.add("prompt",ze,gt=>[gt,_],{ko:W*A},[pt,y,g,mt,o]),t.add("prompt",At,Tt(x,this.o.projectedText?"16x16":"32x16"),{arow:x,wo:T.out.wo,so:T.out.so},[mt,r,st,p,o]),t.add("prompt",wt,Ot,{lg:T.n2w,lb:T.n2b},[st,r,Z,o]),t.add("prompt",I,Tt(k,this.o.projectedText?"16x16":"32x32"),{arow:x,wo:T.fc1.wo,so:T.fc1.so},[Z,r,tt,p,o]),t.add("prompt",Wt,Tt(x,this.o.projectedText?"16x16":"32x16"),{arow:k,wo:T.fc2.wo,so:T.fc2.so},[tt,r,st,p,o]))}),t.add("prompt",Ge,[1],{},[o])}setLists(t){this.stepList=t.step,this.promptList=t.prompt}encodeSteps(t,e){kt(t,this.stepList,e)}encodePrompt(t,e){kt(t,this.promptList,1,e)}stateWords({pos:t,rows:e=0,seed:r=0,temperature:o=.3,after:s=1,limit:i=Bt}){let a=new Uint32Array(ut);return a[G.pos]=t,a[G.rows]=e,a[G.seed]=r>>>0,a[G.scale]=je(Math.sqrt(o)),a[G.after]=s,a[G.limit]=i,a}inputRow(t,e){let r=this.w.host.inLinear,o=this.D,s=new Float32Array(o);for(let i=0;i<o;i++){let a=e[i];for(let f=0;f<32;f++)a+=r[i*32+f]*t[f];s[i]=a}return s}};var et=[1,2,4,8],Ee=8,X=1920,Me=480,Ut=512,Vt=Et,ht=class{constructor(t,e,{subgroups:r,mimi:o}){this.lm=t,this.cw=e,this.subgroups=r;let{device:s}=t,i=this.D=o.transformer_d_model;this.heads=o.transformer_num_heads,this.FF_DIM=o.transformer_dim_feedforward;let a=this.nf=o.n_filters;this.k0=o.kernel_size,this.kRes=o.residual_kernel_size,this.kLast=o.last_kernel_size;let f=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,l=16*Ee,u=(d,m,w,y)=>({name:d,ctx:m,rate:w,ch:y,buf:s.createBuffer({size:(m+w*l)*y*4,usage:f,label:d})});this.tr=u("tr",this.k0-1,1,i),this.s0=u("s0",1,1,8*a),this.s1=u("s1",this.kRes-1,6,4*a),this.s1r=u("s1r",1,6,4*a),this.s2=u("s2",this.kRes-1,30,2*a),this.s2r=u("s2r",1,30,2*a),this.s3=u("s3",this.kRes-1,120,a),this.s3r=u("s3r",this.kLast-1,120,a),this.ctxStages=[this.tr,this.s0,this.s1,this.s1r,this.s2,this.s2r,this.s3,this.s3r],this.s1h=u("s1h",0,6,2*a),this.s2h=u("s2h",0,30,a),this.s3h=u("s3h",0,120,a/2);let c=(d,m)=>s.createBuffer({size:d*4,usage:f,label:m});this.UP=e.inProj?c(l*Ut,"codec-up"):null,this.H=c(l*i,"codec-h"),this.QKV=c(l*3*i,"codec-qkv"),this.Q=c(l*i,"codec-q"),this.ATT=c(l*i,"codec-att"),this.FF=c(l*this.FF_DIM,"codec-ff"),this.KR=c(e.layers.length*Vt*i,"codec-kring"),this.VR=c(e.layers.length*Vt*i,"codec-vring"),this.audio=c(Ee*X,"audio")}addLists(t){let{lm:e,cw:r}=this,o=this.subgroups,s={gemm:t.layout("gemm",["ro","ro","rw","ro","ro"]),ln:t.layout("ln",["ro","ro","rw","ro"]),cin:t.layout("cin",["ro","ro","rw","ro"]),rope:t.layout("rope",["ro","rw","rw","rw","ro"]),attn:t.layout("cattn",["ro","ro","ro","rw","ro"]),shift:t.layout("shift",this.ctxStages.map(()=>"rw"))},{W:i,st:a}=e,f=e.DR,l=(_,$,k,S=1)=>$<=4?"thin":$<=32||k===32?"32x32":_<=16?"16x16":_>=256&&$>=64&&S>1?"64x64":"32x32",u=_=>t.pipe(`codec-gemm-${JSON.stringify(_)}`,s.gemm,Pt({gate:!0,..._})),{D:c,FF_DIM:d,nf:m}=this,w=t.pipe("codec-ln",s.ln,Mt({sg:o,gate:!0,D:c})),y=t.pipe("codec-in",s.cin,Se()),g=t.pipe("codec-rope",s.rope,_e({D:c})),p=t.pipe("codec-attn",s.attn,ve({sg:o,D:c})),b=(_,$,k)=>{let[S,j]=qt(k);return[Math.ceil($/j),Math.ceil(_/S)]},x=(_,$,k,S,j)=>{let B=l($,k.N,k.K,k.phases??1),P=b($,k.N,B);k.phases>1&&P.push(k.phases),t.add(_,u({...k,tile:B}),P,S,j)};for(let _ of et){let $=16*_,k=`codec${_}`,S=this.tr.ctx*c,j=r.inProj;if(t.add(k,y,[Math.ceil($*Ut/256)],{M:$,wo:r.quant.wo,lg:r.embStd,lb:r.embMean,bo:r.up,yb:j?0:S},[e.LATS,i,j?this.UP:this.tr.buf,a]),j){let M=j.bo!==null;x(k,$,{K:Ut,N:c,bias:M},{M:$,arow:Ut,wo:j.wo,...M?{bo:j.bo}:{},yb:S},[this.UP,i,this.tr.buf,f,a])}r.layers.forEach((M,O)=>{let N=O*Vt*c;t.add(k,w,[$],{ab:S,lg:M.n1w,lb:M.n1b},[this.tr.buf,i,this.H,a]),x(k,$,{K:c,N:3*c},{M:$,arow:c,wo:M.qkv.wo},[this.H,i,this.QKV,f,a]),t.add(k,g,[$],{M:$,ko:N},[this.QKV,this.Q,this.KR,this.VR,a]),t.add(k,p,[$,this.heads],{ko:N},[this.Q,this.KR,this.VR,this.ATT,a]),x(k,$,{K:c,N:c,res:"ls"},{M:$,arow:c,wo:M.out.wo,yb:S,lso:M.ls1},[this.ATT,i,this.tr.buf,f,a]),t.add(k,w,[$],{ab:S,lg:M.n2w,lb:M.n2b},[this.tr.buf,i,this.H,a]),x(k,$,{K:c,N:d,act:"gelu"},{M:$,arow:c,wo:M.fc1.wo},[this.H,i,this.FF,f,a]),x(k,$,{K:d,N:c,res:"ls"},{M:$,arow:d,wo:M.fc2.wo,yb:S,lso:M.ls2},[this.FF,i,this.tr.buf,f,a])});let B={buf:this.audio,ctx:0},P=(M,O,N,{cin:R,cout:K,k:h,elu:v,eluY:E=!1,res:F})=>{let z=(O===B?M.rate:O.rate)*$;x(k,z,{K:h*R,N:K,eluA:v,eluY:E,bias:!0,res:F?"add":"none"},{M:z,ab:(M.ctx-(h-1))*R,arow:R,wo:N.wo,bo:N.bo,yb:O.ctx*K,rb:F?F.ctx*K:0},[M.buf,i,O.buf,F?F.buf:f,a])},A=(M,O,N,{cin:R,cout:K,s:h,elu:v=!1})=>{let E=M.rate*$;x(k,E,{K:2*R,N:K,phases:h,eluA:v,bias:!0},{M:E,ab:(M.ctx-1)*R,arow:R,wo:N.wo,wph:N.wph,bo:N.bo,yb:O.ctx*K},[M.buf,i,O.buf,f,a])},q=r.seanet,U=this.kRes;P(this.tr,this.s0,q.init,{cin:c,cout:8*m,k:this.k0,elu:!1,eluY:!0}),A(this.s0,this.s1,q.up[0],{cin:8*m,cout:4*m,s:6,elu:!1}),P(this.s1,this.s1h,q.res[0][0],{cin:4*m,cout:2*m,k:U,elu:!0,eluY:!0}),P(this.s1h,this.s1r,q.res[0][1],{cin:2*m,cout:4*m,k:1,elu:!1,eluY:!0,res:this.s1}),A(this.s1r,this.s2,q.up[1],{cin:4*m,cout:2*m,s:5,elu:!1}),P(this.s2,this.s2h,q.res[1][0],{cin:2*m,cout:m,k:U,elu:!0,eluY:!0}),P(this.s2h,this.s2r,q.res[1][1],{cin:m,cout:2*m,k:1,elu:!1,eluY:!0,res:this.s2}),A(this.s2r,this.s3,q.up[2],{cin:2*m,cout:m,s:4,elu:!1}),P(this.s3,this.s3h,q.res[2][0],{cin:m,cout:m/2,k:U,elu:!0,eluY:!0}),P(this.s3h,this.s3r,q.res[2][1],{cin:m/2,cout:m,k:1,elu:!1,eluY:!0,res:this.s3}),P(this.s3r,B,q.final,{cin:m,cout:1,k:this.kLast,elu:!1});let L=t.pipe(`codec-shift${_}`,s.shift,Ae(this.ctxStages,$));t.add(k,L,[Math.ceil(Math.max(...this.ctxStages.map(M=>M.ctx*M.ch))/256)],{},this.ctxStages.map(M=>M.buf))}}setLists(t){this.lists=Object.fromEntries(et.map(e=>[e,t[`codec${e}`]]))}reset(t){for(let e of this.ctxStages)t.clearBuffer(e.buf,0,e.ctx*e.ch*4)}encode(t,e){kt(t,this.lists[e])}dispatchesPerChunk(t){return this.lists[t].length}};function Pe(n,t){for(let e=0;e<n.length&&t+e<Me;e++)n[e]*=.5-.5*Math.cos(Math.PI*(t+e)/Me)}var co={sample_rate:24e3,frame_rate:12.5,dimension:512,quantizer_dimension:32,quantizer_output_dimension:512,n_residual_layers:1,last_kernel_size:3,residual_kernel_size:3,dilation_base:2,compress:2,transformer_context:250,transformer_max_period:1e4};function qe(n){let t=n?.flow_lm,e=n?.mimi;if(!t||!e)return"the config has no flow_lm or mimi section";let r=n.model_id?"erf":"tanh",o=t.flow_type??"lsd",s=[[(t.gelu??r)!=="erf",`the flow LM's ${t.gelu??r} GELU (only the exact, erf, GELU is written)`],[(e.gelu??r)!=="erf",`the Mimi decoder's ${e.gelu??r} GELU (only the exact, erf, GELU is written)`],[o!=="lsd"&&o!=="drifting",`the ${t.flow_type} flow head (only LSD and drifting are written)`],[o==="lsd"&&(n.lsd_decode_steps??1)!==1,`lsd_decode_steps ${n.lsd_decode_steps} (only one solver step is written)`],[![256,384,512].includes(t.d_model),`a flow LM of width ${t.d_model} (256, 384 and 512 are written)`],[t.num_heads*64!==t.d_model,`${t.num_heads} attention heads of a ${t.d_model}-wide flow LM (heads of 64 channels are written)`],[t.num_kv_heads!==void 0&&t.num_kv_heads!==t.num_heads,`grouped-query attention (num_kv_heads ${t.num_kv_heads})`],[t.attn_dim!==void 0&&t.attn_dim!==t.d_model,`attn_dim ${t.attn_dim}`],[t.z_dim!==void 0,`a z_proj (z_dim ${t.z_dim})`],[!(t.dim_feedforward>0&&t.dim_feedforward%32===0),`a feed-forward width of ${t.dim_feedforward} (multiples of 32 are written)`],[!(t.flow_dim>0&&t.flow_dim%32===0&&t.flow_dim<=512),`a flow net of width ${t.flow_dim} (multiples of 32 up to 512 are written)`],[t.ldim!==32,`${t.ldim}-wide latents (32 are written)`],[!(t.lut_dim>0),`a text table of width ${t.lut_dim}`],[t.max_period!==1e4,`a RoPE period of ${t.max_period} (10000 is written)`],[!(t.num_layers>=1),`${t.num_layers} flow-LM layers`],[!(t.flow_depth>=1),`a flow net of depth ${t.flow_depth}`],[(n.prefix_sinks?.length??0)>0,"prefix sinks"],[(n.audio_delay??0)!==0,`an audio delay of ${n.audio_delay} frames`],[(n.voices?.length??0)>0,"baked-in voices"],[JSON.stringify(e.ratios)!=="[6,5,4]",`Mimi ratios ${JSON.stringify(e.ratios)} ([6, 5, 4] are written)`],[!(e.transformer_layer_scale>0),"a Mimi transformer without layer scale"],[![128,256,384,512].includes(e.transformer_d_model),`a Mimi transformer of width ${e.transformer_d_model} (128, 256, 384 and 512 are written)`],[e.transformer_num_heads*64!==e.transformer_d_model,`${e.transformer_num_heads} attention heads of a ${e.transformer_d_model}-wide Mimi transformer (heads of 64 channels are written)`],[(e.decoder_dimension??e.dimension)!==e.transformer_d_model,`a Mimi decoder of width ${e.decoder_dimension??e.dimension} behind a ${e.transformer_d_model}-wide transformer`],[!(e.transformer_num_layers>=1),`${e.transformer_num_layers} Mimi transformer layers`],[!(e.transformer_dim_feedforward>0&&e.transformer_dim_feedforward%32===0),`a Mimi feed-forward width of ${e.transformer_dim_feedforward} (multiples of 32 are written)`],[!(e.n_filters>0&&e.n_filters%32===0&&e.n_filters<=64),`a SEANet of ${e.n_filters} filters (32 and 64 are written)`],[e.kernel_size!==3&&e.kernel_size!==7,`a SEANet first kernel of ${e.kernel_size} (3 and 7 are written)`]];for(let[i,a]of s)if(i)return`the WebGPU engine does not run ${a}`;for(let[i,a]of Object.entries(co))if(e[i]!==a)return`the WebGPU engine does not run this Mimi decoder (${i} ${e[i]}, ${a} is written)`;return null}var ho=8;function Be(n,t){for(let e=0;e<t.flow_lm.num_layers;e++)for(let r of["self_attn.in_proj","self_attn.out_proj","linear1","linear2"]){let o=`flow_lm.transformer.layers.${e}.${r}.weight`,s=n.tensors.get(o);if(!s)return`the weights have no tensor ${o}`;if(s.type!==ho)return`the WebGPU engine reads q8_0 weights, and ${o} has ggml type ${s.type}`}return null}function Ue(n){if(!n.features.has("subgroups"))return{subgroups:!1,reason:"the adapter has no subgroups"};let{subgroupMinSize:t,subgroupMaxSize:e}=n.info??{};return t!==32||e!==32?{subgroups:!1,reason:`the adapter's subgroups are ${t??"?"} to ${e??"?"} wide, not 32`}:{subgroups:!0,reason:"32-wide subgroups"}}function Fe(n){let t=BigInt.asUintN(64,BigInt(n));return Number(BigInt.asUintN(32,t^t>>32n))}var Oe=2,ot=ut*4,po=6400+ot+et[et.length-1]*X*4,Ft=class n{static async create(t,{gguf:e,config:r,conditions:o,subgroups:s}){let i=qe(r);if(i)throw new Error(i);let a=ee(e),f=Be(a,r);if(f)throw new Error(f);let l=ie(a,r),u=l.blob.finish(),c=t.limits.maxStorageBufferBindingSize;if(u.byteLength>c)throw new Error(`the weights take ${u.byteLength} bytes on the GPU, more than the ${c} one storage binding allows here`);let d=t.createBuffer({label:"weights",size:u.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});t.queue.writeBuffer(d,0,u),t.queue.writeBuffer(d,l.top.cond*4,o);let m=globalThis.navigator?.gpu?.wgslLanguageFeatures?.has("packed_4x8_integer_dot_product")??!1,w=new dt(t,l,d,{subgroups:s,dp4a:m,eosThreshold:r.eos_threshold??4,flowLm:r.flow_lm}),y=new ht(w,l.codec,{subgroups:s,mimi:r.mimi}),g=new ft(t);w.addLists(g),y.addLists(g);let p=await g.build();return w.setLists(p),y.setLists(p),new n(t,l,w,y,o)}constructor(t,e,r,o,s){this.device=t,this.w=e,this.lm=r,this.codec=o,this.x0=r.inputRow(e.host.bos,s),this.voices=[],this.cachedVoice=-1,this.cposWord=new Uint32Array(1),this.readbacks=Array.from({length:Oe},()=>t.createBuffer({label:"readback",size:po,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}))}#t=Promise.resolve();#e(t){let e=this.#t.then(t);return this.#t=e.catch(()=>{}),e}get dispatches(){return{step:this.lm.stepList.length,prompt:this.lm.promptList.length,codecChunk:this.codec.dispatchesPerChunk(8)}}addVoice(t){return this.#e(()=>this.#o(t))}async#o(t){let{lm:e,device:r}=this,o=e.D,s=t.frames;if(s>H)throw new Error(`the voice prompt has ${s} frames, more than the ${H} the WebGPU engine takes`);if(t.kind==="kv"){if(t.k.length!==e.layers||t.v.length!==e.layers)throw new Error(`the voice's KV cache has ${t.k.length} key and ${t.v.length} value layers, the model ${e.layers}`);for(let l of[...t.k,...t.v])if(l.length!==s*o)throw new Error(`the voice's KV cache has ${l.length} values in a layer, not ${s} frames of ${o}`)}let i=s*o*2,a=r.createBuffer({label:"voice",size:Math.max(16,2*e.layers*i),usage:GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});if(t.kind==="kv")for(let l=0;l<e.layers;l++)r.queue.writeBuffer(a,2*l*i,We(t.k[l],s*o)),r.queue.writeBuffer(a,(2*l+1)*i,We(t.v[l],s*o));else{this.cachedVoice=-1,r.queue.writeBuffer(e.ROWS,0,t.rows),r.queue.writeBuffer(e.st,0,e.stateWords({pos:0,rows:s}));let l=r.createCommandEncoder(),u=l.beginComputePass();e.encodePrompt(u,s),u.end();let c=e.layerBytes();for(let d=0;d<e.layers;d++)l.copyBufferToBuffer(e.KC,d*c,a,2*d*i,i),l.copyBufferToBuffer(e.VC,d*c,a,(2*d+1)*i,i);r.queue.submit([l.finish()])}await r.queue.onSubmittedWorkDone(),this.voices.push({kv:a,frames:s});let f=this.voices.length-1;return this.cachedVoice=t.kind==="kv"?this.cachedVoice:f,f}speakChunk(t,{voice:e,seed:r,temperature:o,onAudio:s,cancelled:i=()=>!1}){return this.#e(()=>this.#r(t,{voice:e,seed:r,temperature:o,onAudio:s,cancelled:i}))}async#r(t,{voice:e,seed:r,temperature:o,onAudio:s,cancelled:i}){let{device:a,lm:f}=this,l=e===null?mo:this.voices[e];if(!l)throw new Error(`unknown voice index ${e}`);let u=t.tokens.length;if(u>H)throw new Error(`a chunk of ${u} tokens is more than the ${H} the WebGPU engine prompts at once`);let c=Math.min(t.frameBudget,Bt,ct-l.frames-u-1),d=this.w.host.embed,m=f.D,w=new Float32Array(Math.max(1,u)*m);return t.tokens.forEach((y,g)=>w.set(d.subarray(y*m,y*m+m),g*m)),a.queue.writeBuffer(f.ROWS,0,w),a.queue.writeBuffer(f.X,0,this.x0),a.queue.writeBuffer(f.st,0,f.stateWords({pos:l.frames,rows:u,seed:r,temperature:o,after:t.framesAfterEos,limit:c})),new Dt(this,{voiceIndex:e,voice:l,tokens:u,maxFrames:c,onAudio:s,cancelled:i}).run()}},Dt=class{issued=0;decodes=0;keep=null;delivered=0;flight=[];constructor(t,{voiceIndex:e,voice:r,tokens:o,maxFrames:s,onAudio:i,cancelled:a}){this.engine=t,this.voiceIndex=e,this.voice=r,this.tokens=o,this.maxFrames=s,this.onAudio=i,this.cancelled=a,this.free=[...t.readbacks]}async run(){let t=this.cancelled();try{for(;;){let e=this.keep??this.maxFrames;for(;!t&&this.flight.length<Oe&&this.issued<e;)this.#t();let r=this.flight[0];if(!r)break;await r.mapped,!t&&this.cancelled()&&(t=!0);let o=this.#r(r,!t);if(o&&(Pe(o,this.delivered*X),this.delivered+=o.length/X,this.onAudio(o)),!t&&this.keep!==null&&this.delivered>=this.keep)break}}finally{for(let e of this.flight)e.buffer.mapState!=="unmapped"&&e.buffer.unmap()}return{frames:this.delivered,cancelled:t}}#t(){let{device:t,lm:e,codec:r}=this.engine,o=this.issued,s=this.#o(),i=800*s+ot+s*X*4,a=this.free.pop(),f=t.createCommandEncoder();this.decodes===0&&this.#e(f);let l=f.beginComputePass();this.decodes===0&&this.tokens>0&&e.encodePrompt(l,this.tokens),e.encodeSteps(l,s),r.encode(l,s),l.end(),f.copyBufferToBuffer(e.st,0,a,0,ot),f.copyBufferToBuffer(r.audio,0,a,ot,s*X*4),o>0&&(this.engine.cposWord[0]=o,t.queue.writeBuffer(e.st,G.cpos*4,this.engine.cposWord)),f.copyBufferToBuffer(e.PART,4096*4,a,ot+s*X*4,s*800),t.queue.submit([f.finish()]);let u=a.mapAsync(GPUMapMode.READ,0,i);u.catch(()=>{}),this.flight.push({buffer:a,mapped:u,first:o,frames:s,bytes:i}),this.issued+=s,this.decodes++}#e(t){let{lm:e,codec:r}=this.engine,{kv:o,frames:s}=this.voice,i=s*e.D*2,a=e.layerBytes();if(this.voiceIndex===null)this.engine.cachedVoice=-1;else if(i>0&&this.engine.cachedVoice!==this.voiceIndex){for(let f=0;f<e.layers;f++)t.copyBufferToBuffer(o,2*f*i,e.KC,f*a,i),t.copyBufferToBuffer(o,(2*f+1)*i,e.VC,f*a,i);this.engine.cachedVoice=this.voiceIndex}r.reset(t)}#o(){let t=et.filter(r=>this.issued+r<=this.maxFrames);if(this.keep!==null){let r=t.find(o=>this.issued+o>=this.keep);if(r!==void 0)return r}let e=this.decodes?this.decodes===1&&this.engine.lm.o.projectedText?4:et.at(-1):1;return t.filter(r=>r<=e).at(-1)}#r(t,e){let r=null;try{if(e){let o=t.buffer.getMappedRange(0,t.bytes);this.#s(new Uint32Array(o,0,ut));let s=Math.min(t.frames,(this.keep??1/0)-t.first);s>0&&this.engine.onScores?.(new Float32Array(o,ot+t.frames*X*4,s*200),200),s>0&&(r=new Float32Array(o,ot,s*X).slice())}}finally{t.buffer.unmap(),this.flight.shift(),this.free.push(t.buffer)}return r}#s(t){this.keep===null&&(t[G.end]!==0?this.keep=Math.min(t[G.end],this.maxFrames):t[G.stop]!==0&&(this.keep=Math.min(t[G.frame],this.maxFrames)))}},mo={kv:null,frames:0};function We(n,t){let e=new Uint16Array(t+(t&1));for(let r=0;r<t;r++)e[r]=ne(n[r]);return new Uint32Array(e.buffer)}function wo(n,t){let e;try{e=new WebAssembly.Instance(new WebAssembly.Module(t)).exports}catch{return null}let{buffer:r}=e.memory,o=new Float64Array(r,0,256*64),s=new Float64Array(r,o.byteLength,64),i=new Float32Array(r,s.byteOffset+s.byteLength,256),a=0;for(let f=0;f<256;f+=8)for(let l=0;l<64;l++)for(let u=0;u<8;u++)o[a++]=n[(f+u)*64+l];return f=>(s.set(f),e.project(),i.slice())}function Ne(n,t,e){if(!n.projection)return n.embedding;let r=n.projection,o=n.embedding;if(t!==256||r.length!==256*64||o.length%64)throw Error("Unsupported text projection");let s=wo(r,e)??(a=>{let f=new Float32Array(t);for(let l=0;l<t;l++){let u=0;for(let c=0;c<64;c++)u+=r[l*64+c]*a[c];f[l]=u}return f}),i=[];return{subarray(a){let f=a/t;return i[f]??=s(o.subarray(f*64,(f+1)*64))}}}var Re=Yt("AGFzbQEAAAABBAFgAAADAgEABQMBAAMHFAIGbWVtb3J5AgAHcHJvamVjdAAACtsBAdgBAgN/BXsDQP0MAAAAAAAAAAAAAAAAAAAAACEDIAMhBCADIQUgAyEGQQAhAgNAIAL9CgOAgAghByADIAcgAf0ABAD98gH98AEhAyAEIAcgAf0ABBD98gH98AEhBCAFIAcgAf0ABCD98gH98AEhBSAGIAcgAf0ABDD98gH98AEhBiABQcAAaiEBIAJBCGoiAkGABEkNAAsgACAD/V79WwOAhAgAIAAgBP1e/VsDiIQIACAAIAX9Xv1bA5CECAAgACAG/V79WwOYhAgAIABBIGoiAEGACEkNAAsL");async function go(n){let t=await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});if(!t)throw Error("No WebGPU adapter");let e=!n&&Ue(t).subgroups,r=await t.requestDevice({requiredFeatures:e?["subgroups"]:[]});return{subgroups:e,device:r}}async function ir(n,{shared:t=!1}={}){let e=Ht(n).catch(s=>({error:s})),{subgroups:r,device:o}=await go(t);try{let L=function(h){if(U===h)return;let v=s.voices?.indexOf(h)??-1;if(v<0&&h!==void 0)throw Error("unknown voice");let E=v<0?q:A.subarray(v*q.length,(v+1)*q.length);o.queue.writeBuffer(c,f.top.cond*4,E),B.x0=w.inputRow(f.host.bos,E),U=h},N=function(h){if(!(!h||typeof h!="object"||O.has(h)||ArrayBuffer.isView(h)))if(O.add(h),h instanceof GPUBuffer)u.bytes+=h.size;else for(let v of Object.values(h))N(v)},{h:s,body:i,error:a}=await e;if(a)throw a;let{layout:f,config:l}=s;o.pushErrorScope("validation");let u={bytes:0},c=o.createBuffer({label:"weights",size:s.bytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST}),d=navigator.gpu.wgslLanguageFeatures?.has("packed_4x8_integer_dot_product")??!1,m=Qt[l.model_id.sig];if(!m)throw Error("Unsupported Phonon model");l.flow_lm.selected=m.head;let w=new dt(o,f,c,{subgroups:r,dp4a:d,eosThreshold:l.eos_threshold??4,flowLm:l.flow_lm,projectedText:!!s.fields.projection}),y=new ht(w,f.codec,{subgroups:r,mimi:l.mimi}),g=new ft(o);w.addLists(g),y.addLists(g);let p=g.build();p.catch(()=>{});let b=Jt(s.tokenizer),x=await i,_=performance.now(),{host:$,words:k}=te(x,s),S=performance.now();o.queue.writeBuffer(c,0,k),o.queue.writeBuffer(c,f.top.cond*4,$.conditions),f.host={bos:$.bos.slice(),inLinear:$.inLinear.slice(),embed:Ne({embedding:$.embedding.slice(),projection:$.projection?.slice()},w.D,Re)};let j=await p;w.setLists(j),y.setLists(j);let B=new Ft(o,f,w,y,$.conditions),P=s.frames?await B.addVoice({kind:"rows",rows:$.rows,frames:s.frames}):null,A=$.voiceTable?.slice(),q=$.conditions.slice(),U,M=await o.popErrorScope();if(M)throw Error(M.message);let O=new Set;N(B);let R=!1,K=!1;return{voices:s.voices??[],info:{mode:s.mode,subgroups:r,dp4a:d,unpack:S-_,gpuBufferLowerBound:u.bytes,dispatches:B.dispatches},plan:h=>zt(b,h),close(){K=!0,o.destroy()},lost:o.lost,async speak(h,{voice:v,seed:E=1,temperature:F=.3,onAudio:z=()=>{},signal:rt,onWord:st}={}){if(K)throw Error("Speech engine is closed");if(R)throw Error("Another utterance is running");R=!0;try{L(v);let Z=zt(b,h),St=Fe(E),pt=[],mt=0;for(let tt=0;tt<Z.length&&!rt?.aborted;tt++){let wt=Z[tt].tokens.map(I=>b.pieces[I]),nt=wt.length,$t=Xt(wt,m.lag,mt,I=>{pt.push(I),st?.(I)}),At=0;B.onScores=(I,Wt)=>{for(let it=0;it<I.length;it+=Wt)$t.row(I.subarray(it,it+nt))},await B.speakChunk(Z[tt],{voice:P,seed:(St^Math.imul(tt+1,2654435769))>>>0,temperature:F,onAudio:I=>{At+=I.length,$t.audio(I),z(I)},cancelled:()=>!!rt?.aborted}),rt?.aborted||$t.finish(),mt+=At/24e3}return pt}finally{B.onScores=null,R=!1}}}}catch(s){throw o.destroy(),s}}export{ir as load};
