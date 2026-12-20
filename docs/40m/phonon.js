function he(s,e,t){let r=e.length,n=new Float32Array(t);for(let o=0;o<t;o++){let a=0;for(let i=0;i<r;i++)a+=s[o*r+i]*e[i];n[o]=a}return n}function ge(s,e){let r=new Float32Array(128);for(let i=0;i<64;i++){let u=1e3*e/1e4**(i/63);r[i]=Math.cos(u),r[64+i]=Math.sin(u)}let n=he(s.speakersProj,s.speakers,512),o=he(s.durationProj,r,512);for(let i=0;i<512;i++)n[i]+=o[i];let a=he(s.latentProj,s.bos,512);for(let i=0;i<512;i++)a[i]+=n[i];return{cond:n,bos:a}}var J=[[.77,.6],[.8,.45],[.84,.3],[.93,.15],[1,0],[1.07,-.15],[1.22,-.3],[1.3,-.45]];function je(s){let e=J.findIndex(([a])=>s<=a);if(e===0)return J[0][1];if(e<0)return J.at(-1)[1];let[t,r]=J[e-1],[n,o]=J[e];return r+(s-t)/(n-t)*(o-r)}var q={pos:0,frame:1,end:2,chunk:3,text:4,after:5,seed:6,scale:7},K=32;var Te=s=>Object.keys(s.tensors).filter(e=>/^l\d+\.qkv$/.test(e)).length;function yt(s){let e=new DataView(s),t=Number(e.getBigUint64(0,!0)),r=JSON.parse(new TextDecoder().decode(new Uint8Array(s,8,t))),n=8+t,o=new Map;for(let[a,i]of Object.entries(r)){if(a==="__metadata__")continue;let[u,c]=i.data_offsets,l=s.slice(n+u,n+c),f;if(i.dtype==="F32")f=new Float32Array(l);else if(i.dtype==="BF16"){let h=new Uint16Array(l),b=new Uint32Array(h.length);for(let d=0;d<h.length;d++)b[d]=h[d]<<16;f=new Float32Array(b.buffer)}else throw new Error(`Unexpected tensor type ${i.dtype} for ${a}`);o.set(a,{shape:i.shape,data:f})}return o}function ze(s){let e=new Float32Array(1),t=new Uint32Array(e.buffer),r=new Uint16Array(s.length);for(let n=0;n<s.length;n++){e[0]=s[n];let o=t[0],a=o>>>16&32768,i=o>>>23&255,u=o&8388607;if(i===255){r[n]=a|31744|(u?512:0);continue}let c=i-127+15;if(c>=31){r[n]=a|31744;continue}if(c<=0){if(c<-10){r[n]=a;continue}u|=8388608;let h=14-c,b=u>>h,d=u&(1<<h)-1,y=1<<h-1;(d>y||d===y&&b&1)&&b++,r[n]=a|b;continue}let l=c<<10|u>>13,f=u&8191;(f>4096||f===4096&&l&1)&&l++,r[n]=a|l}return r}function Le(s){let e=new DataView(s).getUint32(0,!0),t=JSON.parse(new TextDecoder().decode(new Uint8Array(s,4,e))),r=Math.ceil((4+e)/4)*4,n={};for(let[o,a]of t.pace)n[o]=new Float32Array(s,r,a),r+=a*4;return{tensors:t.tensors,pace:n,blob:new Uint8Array(s,r)}}function Ce(s){let e=Object.fromEntries(Object.entries(s.pace).map(([t,r])=>[t,r.slice()]));return{tensors:s.tensors,pace:e,blob:new Uint8Array}}function Ne(s){let e=yt(s).get("speaker_wavs");if(!e)throw new Error("The voice file has no speaker_wavs");let[,t,r]=e.shape,n=new Float32Array(r*t);for(let o=0;o<t;o++)for(let a=0;a<r;a++)n[a*t+o]=e.data[o*r+a];return n}var Y=(s,e,t)=>`https://huggingface.co/${s}/resolve/${e}/${t}`,me="phonon-webgpu",Ie="gradium/phonon-voices",Ke="0ee17205f254b5abc43b266c8a0f215565c352f7",be=Y(Ie,Ke,"voices.jsonl"),ve=s=>Y(Ie,Ke,`voices/${s}.safetensors`);var We="phonon-40m-multilingual",we={en:"Delia",fr:"Augustin",de:"Mats",es:"Marcos",pt:"Davi"},De="blixt/phonon-40m-webgpu",Ve="dde41aa27ed6bed7c874621d8b17e77dfece21bf",V=(s,e,t,r)=>({source:{repo:`gradium/${s}`,revision:e},weights:Y(De,Ve,`${s}.int8.bin`),tokenizer:Y(De,Ve,`${s}.tokenizer.5.0.0.json`),languages:t,license:"CC-BY-NC-4.0",align:r}),re={"phonon-40m-en":V("phonon-40m-en","bc7e8ae7e543a7a3e4604753e42fbda76ddf0781",["en"],{layer:6,head:0,lag:3}),"phonon-40m-fr":V("phonon-40m-fr","d91086970206b88efd2c88ca971d0628b5968f0f",["fr"],{layer:4,head:1,lag:3}),"phonon-40m-de":V("phonon-40m-de","79cfc7b47fcfc0b666657b981eb366415023a862",["de"],{layer:3,head:5,lag:2}),"phonon-40m-es":V("phonon-40m-es","e5e052b26e31abd5918ade71d3135e69d51a66f8",["es"],{layer:4,head:6,lag:3}),"phonon-40m-pt":V("phonon-40m-pt","4cbfd742a1555d60eb5399c6d296e9f2e07389e9",["pt"],{layer:4,head:2,lag:3}),"phonon-40m-multilingual":V("phonon-40m-multilingual","1537ce46c64f42903e0d608b132ccb073dac46d2",["en","fr","de","es","pt"],{layer:4,head:1,lag:3})};async function He(){try{return await caches.open(me)}catch{return null}}async function kt(s){try{return await(await He())?.match(s)}catch{return}}async function xt(s,e){try{await(await He())?.put(s,new Response(e))}catch{}}async function $t(s,e){let t=await fetch(s);if(!t.ok||!t.body)throw new Error(`The voice model could not download (${t.status}).`);if(!e)return new Uint8Array(await t.arrayBuffer());let r=Number(t.headers.get("content-length"))||0,n=[],o=0,a=t.body.getReader();for(;;){let{done:c,value:l}=await a.read();if(c)break;n.push(l),o+=l.byteLength,r&&e&&e(Math.min(100,Math.round(o/r*100)))}let i=new Uint8Array(o),u=0;for(let c of n)i.set(c,u),u+=c.byteLength;return i}async function ye(s,e){let t=await kt(s);if(t)return{buffer:await t.arrayBuffer(),stored:Promise.resolve()};let r=await $t(s,e);return{buffer:r.buffer,stored:xt(s,r)}}async function ne(s){let{buffer:e,stored:t}=await ye(s);return await t,e}var p=512,Q=2048,F=125,se=1024,ae=768,R=240,oe=[16,32,64,96,128,160,192,224,256],Xe=4294967294,Je=4294967295,W="1e-5",Ye="1e-6",Qe="10000.0",Bt="4.0",ke=8;function xe(s,e){let t=r=>s.buffer(e*r*4);return{x:t(p),h:t(p),qkv:t(3*p),q:t(p),att:t(p),ff:t(Q)}}function $e(s,e,t){let{B:r,rows:n,cache:o}=t,a=o.kind==="codec"?"chunk":t.text?"text":"none",i={rows:n,pos0:t.pos0},u=[s.layernorm(r.x,r.h,n,`${e}.ln1.w`,`${e}.ln1.b`,W,a),...s.gemm(r.h,`${e}.qkv`,r.qkv,{M:n,K:p,N:3*p,gate:a}),s.ropeKV(r.qkv,r.q,t.kc,t.vc,i,{theta:Qe,cache:o,gate:a})];return t.kvOnly?u:[...u,s.attention(r.q,t.kc,t.vc,r.att,i,{cache:o,gate:a}),...s.gemm(r.att,`${e}.o`,r.x,{M:n,K:p,N:p,res:"add",rbuf:r.x,gate:a}),s.layernorm(r.x,r.h,n,`${e}.ln2.w`,`${e}.ln2.b`,W,a),...s.gemm(r.h,`${e}.fc1`,r.ff,{M:n,K:p,N:Q,act:"gelu",gate:a}),...s.gemm(r.ff,`${e}.fc2`,t.out?.buf??r.x,{M:n,K:Q,N:p,res:"add",rbuf:r.x,yo:t.out?.yo??0,gate:a})]}var ie=class{lats;step;align;g;rows;kc;vc;ids;bos;voiceIn;voiceOps;prefills;tail;cond;ada;fh;ft;z;lat;parts;depth;alignLayer;alignAt;cachedVoice=null;padBuf=new Uint32Array(oe.at(-1));stateBuf=new Uint32Array(8);stateF32=new Float32Array(this.stateBuf.buffer);constructor(e,t,r){this.g=e,this.depth=t,this.alignLayer=r.layer,this.alignAt={lo:F,width:R,head:r.head};let n=oe.at(-1);this.rows=xe(e,n),this.kc=Array.from({length:t},()=>e.buffer(se*p*e.kvBytes)),this.vc=Array.from({length:t},()=>e.buffer(se*p*e.kvBytes)),this.cond=e.buffer(p*4),this.ada=e.buffer(10240*4),this.fh=e.buffer(p*4),this.ft=e.buffer(p*4),this.z=e.buffer(128),this.lat=e.buffer(128),this.lats=e.buffer(ae*32*4),this.ids=e.buffer(n*4),this.bos=e.buffer(p*4),this.parts=e.buffer(ke*8*66*4),this.voiceIn=e.buffer(F*p*4),this.align=e.buffer(ae*R*4),this.tail=this.tailOps(),this.step=[...Array.from({length:t},(o,a)=>this.stepLayer(a)).flat(),...this.tail],this.voiceOps=[...e.gemm(this.voiceIn,"prompt_proj",this.rows.x,{M:F,K:p,N:p,gate:"none"}),...this.layers(F)],this.prefills=new Map(oe.map(o=>[o,[e.embedRows(this.ids,this.rows.x,o,{bos:Xe,pad:Je}),...this.layers(o,F)]]))}layers(e,t=0){let{g:r}=this;return Array.from({length:this.depth},(n,o)=>[...$e(r,`l${o}`,{B:this.rows,rows:e,kc:this.kc[o],vc:this.vc[o],cache:{kind:"lm"},pos0:t,kvOnly:!t&&o===this.depth-1,text:t>0}),...t&&o===this.alignLayer?[r.alignRow(this.rows.q,this.kc[o],this.align,this.alignAt)]:[]]).flat()}voice(e){let{g:t}=this,r=F*p*t.kvBytes,n=t.buffer(2*this.depth*r);t.write(this.voiceIn,0,e);let o=t.encoder();o.run(this.voiceOps);for(let a=0;a<this.depth;a++)o.copy(this.kc[a],0,n,2*a*r,r),o.copy(this.vc[a],0,n,(2*a+1)*r,r);return o.submit(),this.cachedVoice=n,n}start(e,t,r,n,o,a){let{g:i}=this,u=oe.find(f=>f>t.length),c=this.padBuf.subarray(0,u);c.fill(Je),c.set(t),c[t.length]=Xe,i.write(this.ids,0,c);let l=this.stateBuf;if(l.fill(0),l[q.pos]=F+t.length,l[q.after]=a,l[q.text]=t.length,l[q.seed]=n>>>0,this.stateF32[q.scale]=Math.sqrt(o),i.write(i.state,0,l),this.cachedVoice!==r){let f=F*p*i.kvBytes;for(let h=0;h<this.depth;h++)e.copy(r,2*h*f,this.kc[h],0,f),e.copy(r,(2*h+1)*f,this.vc[h],0,f)}e.run(this.prefills.get(u)),e.copy(this.rows.x,t.length*p*4,this.bos,0,p*4),e.copy(this.bos,0,this.rows.x,0,p*4),e.run(this.tail),e.submit(),this.cachedVoice=r}stepLayer(e){let{g:t}=this,r=this.rows,n=`l${e}`;return[t.gemv(r.x,`${n}.qkv`,r.qkv,{K:p,N:3*p,ln:{w:`${n}.ln1.w`,b:`${n}.ln1.b`,eps:W}}),t.attnStep(r.qkv,this.kc[e],this.vc[e],this.parts,{splits:ke,theta:Qe,align:e===this.alignLayer?{at:this.alignAt,buf:this.align}:void 0}),t.gemv(null,`${n}.o`,r.x,{K:p,N:p,res:"add",rbuf:r.x,combine:{splits:ke,parts:this.parts}}),t.gemv(r.x,`${n}.fc1`,r.ff,{K:p,N:Q,act:"gelu",ln:{w:`${n}.ln2.w`,b:`${n}.ln2.b`,eps:W}}),t.gemv(r.ff,`${n}.fc2`,r.x,{K:Q,N:p,res:"add",rbuf:r.x})]}tailOps(){let{g:e}=this,t=this.rows.x,r=Array.from({length:6},(o,a)=>{let i=a*1536;return[e.gemv(this.fh,`fh${a}.fc1.w`,this.ft,{K:p,N:p,bias:`fh${a}.fc1.b`,act:"silu",ln:{w:`fh${a}.ln.w`,b:`fh${a}.ln.b`,eps:Ye,mod:this.ada,ho:i,so:i+512}}),e.gemv(this.ft,`fh${a}.fc2.w`,this.fh,{K:p,N:p,bias:`fh${a}.fc2.b`,res:"gate",rbuf:this.fh,gbuf:this.ada,go:i+1024})]}).flat(),n=6*1536;return[e.gemv(t,"fh.cond.w",this.cond,{K:p,N:p,bias:"fh.cond.b",act:"silu",ln:{w:"norm.w",b:"norm.b",eps:W}}),e.gemv(this.cond,"fh.ada.w",this.ada,{K:p,N:10240,bias:"fh.ada.b"}),e.noise(this.z),e.gemv(this.z,"fh.in.w",this.fh,{K:32,N:p,bias:"fh.in.b"}),...r,e.gemv(this.fh,"fh.out.w",this.lat,{K:p,N:32,bias:"fh.out.b",res:"add",rbuf:this.z,ln:{eps:Ye,mod:this.ada,ho:n,so:n+512}}),e.finishStep(t,this.lat,this.lats,{eps:W,threshold:Bt}),e.gemv(this.lat,"latent_proj",t,{K:32,N:p,res:"vec",vname:"cond"})]}};var Z=[1,3,3,8],Ze=8,ee=1920,_t=251,Be=512,ue=class{audio;g;ops;stages;chunkPos=new Uint32Array(1);constructor(e,t){this.g=e;let r=16*Ze,n=(B,m,$)=>({ctx:B,rate:m,ch:$,buf:e.buffer((B+m*r)*$*4)}),o=n(6,1,512),a=n(1,1,512),i=n(2,6,256),u=n(0,6,128),c=n(1,6,256),l=n(2,30,128),f=n(0,30,64),h=n(1,30,128),b=n(2,120,64),d=n(0,120,32),y=n(2,120,64);this.stages=[o,a,i,c,l,h,b,y],this.audio=e.buffer(Ze*ee*4);let x=xe(e,r),w=[0,1].map(()=>({kc:e.buffer(Be*p*4),vc:e.buffer(Be*p*4)})),A="chunk",S=B=>{let m=16*B,$=(g,P,U,k)=>{if(P.ctx!==k.k-1)throw new Error(`${g} reads ${P.ctx} rows of context`);let v=U===this.audio?{buf:U,ctx:0}:U;return e.gemm(P.buf,`${g}.w`,v.buf,{M:P.rate*m,rowsPerFrame:16*P.rate,K:k.k*k.cin,N:k.cout,bias:`${g}.b`,load:"conv",conv:{cin:k.cin,k:k.k,dil:1,elu:k.elu},res:k.res?"add":"none",rbuf:k.res?.buf,ro:k.res?k.res.ctx*k.cout:0,yo:v.ctx*k.cout,gate:A})},M=(g,P,U,k)=>e.gemm(P.buf,`${g}.w`,U.buf,{M:P.rate*m,rowsPerFrame:16*P.rate,K:2*k.cin,N:k.cout,bias:`${g}.b`,load:"convT",conv:{cin:k.cin,elu:!0,stride:k.s},yo:U.ctx*k.cout,gate:A});return[e.upsample(t,x.x,m),...[0,1].flatMap(g=>$e(e,`d${g}`,{B:x,rows:m,...w[g],cache:{kind:"codec",window:_t,ring:Be},pos0:0,out:g===1?{buf:o.buf,yo:o.ctx*512}:void 0})),...$("s0",o,a,{cin:512,cout:512,k:7,elu:!1}),...M("s1",a,i,{cin:512,cout:256,s:6}),...$("s1r1",i,u,{cin:256,cout:128,k:3,elu:!0}),...$("s1r2",u,c,{cin:128,cout:256,k:1,elu:!0,res:i}),...M("s2",c,l,{cin:256,cout:128,s:5}),...$("s2r1",l,f,{cin:128,cout:64,k:3,elu:!0}),...$("s2r2",f,h,{cin:64,cout:128,k:1,elu:!0,res:l}),...M("s3",h,b,{cin:128,cout:64,s:4}),...$("s3r1",b,d,{cin:64,cout:32,k:3,elu:!0}),...$("s3r2",d,y,{cin:32,cout:64,k:1,elu:!0,res:b}),...$("s4",y,this.audio,{cin:64,cout:1,k:3,elu:!0}),e.shiftRows(this.stages,m)]};this.ops=new Map([...new Set(Z)].map(B=>[B,S(B)]))}reset(e){for(let t of this.stages)e.clear(t.buf,0,t.ctx*t.ch*4)}encodeChunk(e,t,r){t>0&&(this.chunkPos[0]=16*t,this.g.write(this.g.state,q.chunk*4,this.chunkPos)),e.run(this.ops.get(r))}};var At=.3,Pt=1,St=3,Mt=4,Ot=12.5,_e=16,Ae=Math.max(...Z),ce=class{g;model;lm;codec;voices=new Map;stages;rowsAt;pace=Number.NaN;turn=Promise.resolve();constructor(e,t,r){this.model=t,this.g=e,this.lm=new ie(this.g,Te(t),r),this.codec=new ue(this.g,this.lm.lats),this.rowsAt=_e+Ae*ee*4,this.stages=Array.from({length:e.depth},()=>e.staging(this.rowsAt+Ae*R*4)),this.setPace(0)}ready(){return this.g.ready()}addVoice(e,t){if(t.length!==F*p)throw new Error(`Voice ${e} has ${t.length} values`);this.voices.set(e,this.lm.voice(t))}hasVoice(e){return this.voices.has(e)}setPace(e){if(e===this.pace)return;this.pace=e;let{cond:t,bos:r}=ge(this.model.pace,e);for(let[n,o]of[["cond",t],["bos_embed",r]])this.g.write(this.g.weights,this.model.tensors[n].offset,ze(o))}synthesize(e,t,r={}){let n=this.turn.then(()=>this.run(e,t,r));return this.turn=n.then(()=>{},()=>{}),n}async run(e,t,{seed:r=1,words:n=1/0,pace:o=0,latents:a,cancelled:i=()=>!1,onChunk:u,onRows:c}){if(!this.voices.has(t)){if(!a)throw new Error(`Unknown voice ${t}`);this.addVoice(t,a)}let l=this.voices.get(t);if(this.setPace(o),!e.length)return{chunks:[]};if(e.length>R)throw new Error(`Text too long: ${e.length} tokens`);let{g:f,lm:h,codec:b}=this,d=Math.min(ae,se-F-e.length-1,Math.ceil((e.length/3+2)*Ot)),y=n<=Mt?St:Pt,x=f.encoder();b.reset(x),h.start(x,e,l,r,At,y);let w=1,A=0,S=0,B=0,m=null,$=[],M=[...this.stages],g=[],P=()=>{let v=M.pop();x=f.encoder();let O=Z[Math.min(S,Z.length-1)],I=Math.min(d,m??Math.max(w,A+O)),D=[];for(;w<I;w++)D.push(...h.step);x.run(D);let L=m??w,j=-1;A<L&&(A+O<=L||m!==null)&&(j=A,b.encodeChunk(x,j,O),A+=O,S++),x.read(f.state,0,v,0,16),j>=0&&x.read(b.audio,0,v,_e,O*ee*4);let T=B;if(w>T){if(w-T>Ae)throw new Error(`${w-T} alignment rows in one submit`);let C=R*4;x.read(h.align,T*C,v,this.rowsAt,(w-T)*C),B=w}x.submit(),g.push({stage:v,f0:j,size:O,n:w,r0:T,ready:v.map()})},U=async()=>{let v=g[0];await v.ready;let O=v.stage.range(),I=new Uint32Array(O,0,4)[q.end];m===null&&I&&(m=Math.min(I,d)),m===null&&v.n>=d&&(m=d);let D=Math.min(v.n,m??1/0);if(c&&D>v.r0){let L=e.length,j=new Float32Array(O,this.rowsAt,(v.n-v.r0)*R),T=new Float32Array((D-v.r0)*L);for(let C=0;C<D-v.r0;C++)T.set(j.subarray(C*R,C*R+L),C*L);c(T)}if(v.f0>=0&&(m===null||v.f0<m)){let L=Math.min(v.size,(m??1/0)-v.f0),j=new Float32Array(O,_e,L*ee).slice();$.push(j),u?.(j)}g.shift(),v.stage.unmap(),M.push(v.stage)},k=()=>m!==null&&A>=m&&w>=m;try{for(;!i();){for(;g.length<f.depth&&!k();)P();if(!g.length)break;let v=m??1/0;if(k()&&g.every(({r0:O,f0:I})=>O>=v&&(I<0||I>=v)))break;await U()}}finally{for(let{ready:v,stage:O}of g)v.catch(()=>{}),O.unmap()}return i()?null:{chunks:$}}};var _={layernorm:["go","bo"],rows:["rows","pos0"],attention:["rows","pos0","text"],embedRows:["eo","eso","bo"],upsample:["T","wo","wso","mo","so"],shiftRows:["T"],gemm:["M","yo","ro","rows","wo","bo","wso","per"],gemmReduce:["rows","yo","ro","stride","bo","per"],gemv:["xo","yo","ro","go","so","ho","wo","bo","vo","lgo","lbo","wso"],finishStep:["ewo","ebo","ngo","nbo"]};function E(s,e={}){let t=Array.from({length:(4-s.length%4)%4},(r,n)=>`p${n}`);return`struct P { ${[...s,...t].map(r=>`${r}: ${e[r]??"u32"}`).join(", ")} }`}var{pos:le,frame:H,end:G,chunk:X,text:te,after:Rt,seed:Gt,scale:qt}=q,z={none:"",step:`if (st[${G}] != 0u && st[${H}] >= st[${G}]) { return; }`,chunk:`if (st[${G}] != 0u && st[${X}] / 16u >= st[${G}]) { return; }`,text:""},N=`
fn hf(i: u32) -> f32 { let f = unpack2x16float(wv[i >> 3u][(i >> 1u) & 3u]); return select(f.x, f.y, (i & 1u) == 1u); }
fn h4(i: u32) -> vec4<f32> { let q = wv[i >> 3u]; return select(vec4<f32>(unpack2x16float(q.x), unpack2x16float(q.y)), vec4<f32>(unpack2x16float(q.z), unpack2x16float(q.w)), (i & 4u) != 0u); }`,et=(s,e,t)=>`(f32(unpack4xI8(wv[(${s}) / 4u + (${t}) / 16u][((${t}) / 4u) % 4u])[(${t}) % 4u]) * hf(${e} + (${t}) / ${K}u))`,Se=`
fn gelu(v: f32) -> f32 {
  // erf via Abramowitz-Stegun 7.1.26 is too coarse; use a high-precision rational erf.
  let z = v * 0.70710678118654752;
  let a = abs(z);
  let t = 1.0 / (1.0 + 0.5 * a);
  let r = t * exp(-a * a - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  let erfz = select(r - 1.0, 1.0 - r, z >= 0.0);
  return 0.5 * v * (1.0 + erfz);
}
fn silu(v: f32) -> f32 { return v / (1.0 + exp(-v)); }`;function Me(s,e){return s==="gelu"?`gelu(${e})`:s==="silu"?`silu(${e})`:e}function Oe(s,e){return{none:"",add:`v = r[${e}] + v;`,add_y:"v = y[o] + v;",gate:`v = r[${e}] + gv[p.go + n] * v;`,gate_y:"v = y[o] + gv[p.go + n] * v;",vec:"v = v + hf(p.vo + n);"}[s]}function Ut(s){if(s===32)return"fn sumSeg(v: f32, li: u32) -> f32 { return subgroupAdd(v); }";let e="var t = v;";for(let t=s/2;t>=1;t/=2)e+=` t += subgroupShuffleXor(t, ${t}u);`;return`fn sumSeg(v: f32, li: u32) -> f32 { ${e} return t; }`}function tt({eps:s,gate:e}){return`
${E(_.layernorm)}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> st: array<u32>;
var<workgroup> red: array<f32, 128>;
${N}
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &x; _ = &y; _ = &wv; _ = &st;
  ${z[e]}
  ${e==="text"?`if (wid.x > st[${te}]) { return; }`:""}
  ${e==="chunk"?`if (st[${G}] != 0u && st[${X}] + wid.x >= 16u * st[${G}]) { return; }`:""}
  let base = wid.x * 512u;
  var v: array<f32, 4>;
  var s = 0.0;
  for (var i = 0u; i < 4u; i++) { v[i] = x[base + li + i * 128u]; s += v[i]; }
  red[li] = s; workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
  let mean = red[0] / 512.0;
  workgroupBarrier();
  var q = 0.0;
  for (var i = 0u; i < 4u; i++) { let d = v[i] - mean; q += d * d; }
  red[li] = q; workgroupBarrier();
  for (var k = 64u; k > 0u; k >>= 1u) { if (li < k) { red[li] += red[li + k]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / 512.0 + ${s});
  for (var i = 0u; i < 4u; i++) {
    let c = li + i * 128u;
    y[base + c] = (v[i] - mean) * inv * hf(p.go + c) + hf(p.bo + c);
  }
}`}function rt(s){let e=s.kind==="codec";return{kv16:!e,at:e?`st[${X}]`:"0u",gate:z[e?"chunk":"none"],slot:t=>e?`((${t}) % ${s.ring}u)`:`(${t})`,window:e?s.window:0}}function nt({theta:s,cache:e}){let{kv16:t,at:r,gate:n,slot:o}=rt(e),a=o("pos"),i=t?`let kw = (${a} * 512u + h * 64u) / 2u + t;
  kc[kw] = pack2x16float(vec2<f32>(rot(base + 512u, d0, c0, s0), rot(base + 512u, d1, c1, s1)));
  vc[kw] = pack2x16float(vec2<f32>(qkv[base + 1024u + d0], qkv[base + 1024u + d1]));`:`let kb = ${a} * 512u + h * 64u;
  kc[kb + d0] = rot(base + 512u, d0, c0, s0); kc[kb + d1] = rot(base + 512u, d1, c1, s1);
  vc[kb + d0] = qkv[base + 1024u + d0]; vc[kb + d1] = qkv[base + 1024u + d1];`;return`
${E(_.rows)}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> qb: array<f32>;
@group(0) @binding(2) var<storage, read_write> kc: array<${t?"u32":"f32"}>;
@group(0) @binding(3) var<storage, read_write> vc: array<${t?"u32":"f32"}>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: P;
fn rot(base: u32, d: u32, c: f32, s: f32) -> f32 {
  if (d < 32u) { return qkv[base + d] * c - qkv[base + d + 32u] * s; }
  return qkv[base + d] * c + qkv[base + d - 32u] * s;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &qkv; _ = &qb; _ = &kc; _ = &vc; _ = &st;
  ${n}
  let t = gid.x % 32u;
  let h = (gid.x / 32u) % 8u;
  let m = gid.x / 256u;
  if (m >= p.rows) { return; }
  let pos = p.pos0 + ${r} + m;
  let base = m * 1536u + h * 64u;
  let d0 = 2u * t; let d1 = d0 + 1u;
  let a0 = f32(pos) * pow(${s}, -f32(d0 % 32u) / 32.0);
  let a1 = f32(pos) * pow(${s}, -f32(d1 % 32u) / 32.0);
  let c0 = cos(a0); let s0 = sin(a0); let c1 = cos(a1); let s1 = sin(a1);
  qb[m * 512u + h * 64u + d0] = rot(base, d0, c0, s0);
  qb[m * 512u + h * 64u + d1] = rot(base, d1, c1, s1);
  ${i}
}`}function ot({cache:s}){let{kv16:e,at:t,gate:r,slot:n,window:o}=rt(s),a=e?"vec2<u32>":"vec4<f32>",i=(u,c)=>e?`kv(${u}[${c}])`:`${u}[${c}]`;return`
${E(_.attention)}
@group(0) @binding(0) var<storage, read> qb: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<${a}>;
@group(0) @binding(2) var<storage, read> vc: array<${a}>;
@group(0) @binding(3) var<storage, read_write> o: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> qs: array<array<vec4<f32>, 16>, 16>;
var<workgroup> ks: array<array<vec4<f32>, 16>, 16>;
var<workgroup> vs: array<array<vec4<f32>, 16>, 16>;
var<workgroup> sc: array<array<f32, 17>, 16>;
fn kv(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }
fn lo(pos: u32) -> u32 { return ${o?`select(0u, pos + 1u - ${o}u, pos + 1u > ${o}u)`:"0u"}; }
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &qb; _ = &kc; _ = &vc; _ = &o; _ = &st;
  ${r}
  let h = wid.y; let m0 = wid.x * 16u;
  ${e?`if (p.text != 0u && m0 > st[${te}]) { return; }`:`if (st[${G}] != 0u && st[${X}] + m0 >= 16u * st[${G}]) { return; }`}
  let r = li / 16u; let c = li % 16u;
  let m = m0 + r;
  let last = min(m0 + 15u, p.rows - 1u);
  let base = p.pos0 + ${t};
  let pos = base + m;
  let rowOk = m < p.rows;
  let mylo = lo(pos);
  qs[r][c] = select(vec4<f32>(0.0), qb[m * 128u + h * 16u + c] * 0.125, rowOk);
  var mx = -1e30; var l = 0.0; var acc = vec4<f32>(0.0);
  let k0 = lo(base + m0); let k1 = base + last + 1u;   // keys [k0, k1) cover the 16 rows
  for (var t = k0; t < k1; t += 16u) {
    workgroupBarrier();
    let kp = t + r;   // this thread loads key t + r, dims 4c..4c+3
    if (kp < k1) {
      let s = ${n("kp")} * 128u + h * 16u + c;
      ks[r][c ^ r] = ${i("kc","s")}; vs[r][c] = ${i("vc","s")};
    } else { ks[r][c ^ r] = vec4<f32>(0.0); vs[r][c] = vec4<f32>(0.0); }
    workgroupBarrier();
    var d = 0.0;
    for (var e = 0u; e < 16u; e++) { d += dot(qs[r][e], ks[c][e ^ c]); }
    let kc2 = t + c;
    sc[r][c] = select(-1e30, d, rowOk && kc2 <= pos && kc2 >= mylo && kc2 < k1);
    workgroupBarrier();
    var tm = mx;
    for (var j = 0u; j < 16u; j++) { tm = max(tm, sc[r][j]); }
    let scale = exp(mx - tm);
    l *= scale; acc *= scale;
    for (var j = 0u; j < 16u; j++) {
      let s = sc[r][j];
      let pj = select(0.0, exp(s - tm), s > -1e29);
      l += pj; acc += pj * vs[j][c];
    }
    mx = tm;
  }
  if (rowOk) { o[m * 128u + h * 16u + c] = acc / l; }
}`}function st({bos:s,pad:e}){return`
${E(_.embedRows)}
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
${N}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &ids; _ = &wv; _ = &x;
  let c = gid.x % 512u; let i = gid.x / 512u;
  let id = ids[i];
  var v = 0.0;
  if (id == ${s}u) { v = hf(p.bo + c); } else if (id != ${e}u) { v = ${et("p.eo","p.eso","id * 512u + c")}; }
  x[i * 512u + c] = v;
}`}function at(){return`
@group(0) @binding(0) var<storage, read_write> z: array<f32>;
@group(0) @binding(1) var<storage, read> st: array<u32>;
fn pcg(v: u32) -> u32 { var s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) i: u32) {
  _ = &z; _ = &st;
  ${z.step}
  let f = st[${H}];
  let a = pcg(st[${Gt}] ^ pcg(f * 64u + i * 2u)); let b = pcg(a ^ 0x9e3779b9u);
  let u1 = (f32(a >> 8u) + 1.0) / 16777217.0; let u2 = f32(b >> 8u) / 16777216.0;
  z[i] = sqrt(-2.0 * log(u1)) * cos(6.283185307 * u2) * bitcast<f32>(st[${qt}]);
}`}function it(){return`
${E(_.upsample)}
@group(0) @binding(0) var<storage, read> lats: array<f32>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> st: array<u32>;
${N}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &lats; _ = &wv; _ = &y; _ = &st;
  ${z.chunk}
  let c = gid.x % 512u; let tl = gid.x / 512u;
  if (tl >= p.T) { return; }
  let t = st[${X}] + tl; let ph = t % 16u; let q = t / 16u;
  var acc = 0.0;
  for (var j = 0u; j < 2u; j++) {
    if (q < j) { continue; }
    let src = q - j;
    for (var i = 0u; i < 32u; i++) {
      let v = lats[src * 32u + i] * hf(p.so + i) + hf(p.mo + i);
      acc += ${et("p.wo","p.wso","((c * 16u + ph) * 2u + j) * 32u + i")} * v;
    }
  }
  y[tl * 512u + c] = acc;
}`}function ut(s){let e=0,t=s.map(({ctx:r,rate:n,ch:o},a)=>{let i=e;return e+=r*o,`if (gid.x < ${e}u) {
    let j = gid.x - ${i}u;
    b${a}[j] = b${a}[p.T * ${n*o}u + j];
    return;
  }`});return`
${E(_.shiftRows)}
${s.map((r,n)=>`@group(0) @binding(${n}) var<storage, read_write> b${n}: array<f32>;`).join(`
`)}
@group(0) @binding(${s.length}) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  ${s.map((r,n)=>`_ = &b${n};`).join(" ")}
  ${t.join(`
  `)}
}`}function Pe(s,e){return s==="text"?`if (${e} > st[${te}]) { return; }`:s==="chunk"?`if (st[${G}] != 0u && ${e} >= (st[${G}] - st[${X}] / 16u) * p.per) { return; }`:""}function Re({K:s,N:e,act:t="none",bias:r=!1,res:n="none",load:o="linear",conv:a=null,tile:i,splits:u=1,q8:c,gate:l}){let f=o==="convT",h={cin:0,k:1,dil:1,elu:!1,stride:1,...a},b=f?h.stride:1,d=h.cin,y=M=>`select(exp(${M}) - vec4<f32>(1.0), ${M}, ${M} > vec4<f32>(0.0))`,w=`fn loadA(m: u32, k: u32) -> vec4<f32> {
  if (m >= p.M) { return vec4<f32>(0.0); }
  let v = x[(${o==="linear"?`m * ${s}u + k`:o==="conv"?`(m + (k / ${d}u) * ${h.dil}u) * ${d}u + k % ${d}u`:`(m + 1u - k / ${d}u) * ${d}u + k % ${d}u`}) / 4u];
  return ${h.elu&&o!=="linear"?y("v"):"v"};
}`,A=`${E(_.gemm)}
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> st: array<u32>;`;if(e===1&&o==="conv"&&!c&&u===1&&r&&n==="none"&&t==="none")return`
${A}
${N}
${w}
@compute @workgroup_size(${i})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &r; _ = &st;
  ${z[l]}
  let m = wid.y * ${i}u + li;
  if (m >= p.M) { return; }
  ${Pe(l,"m")}
  var v = 0.0;
  for (var k = 0u; k < ${s}u; k += 4u) {
    v += dot(loadA(m, k), h4(p.wo * 2u + k));
  }
  y[p.yo + m] = v + hf(p.bo);
}`;let S=Math.ceil(s/u/32)*32,B=f?b*s:s,m=c?`
    for (var wi = li; wi < 128u; wi += ${i*4}u) {
      let row = wi / 2u; let kq = (wi % 2u) * 16u;
      let n = tn + row;
      let shift = (row >> 2u) & 7u;
      var q = vec4<u32>(0u); var sc = 0.0;
      if (n < ${e}u) {
        let col = wbase + kt + kq;
        q = wv[p.wo / 4u + (n * ${B}u + col) / 16u];
        sc = hf(p.wso + n * ${B/K}u + col / ${K}u);
      }
      let k4 = kq / 4u;
      Bs[row][shift ^ k4] = vec4<f32>(unpack4xI8(q.x)) * sc; Bs[row][shift ^ (k4 + 1u)] = vec4<f32>(unpack4xI8(q.y)) * sc;
      Bs[row][shift ^ (k4 + 2u)] = vec4<f32>(unpack4xI8(q.z)) * sc; Bs[row][shift ^ (k4 + 3u)] = vec4<f32>(unpack4xI8(q.w)) * sc;
    }`:`
    for (var wi = li; wi < 256u; wi += ${i*4}u) {
      let row = wi / 4u; let kq = (wi % 4u) * 8u;
      let n = tn + row;
      let shift = (row >> 2u) & 7u;
      var q = vec4<u32>(0u);
      if (n < ${e}u) { q = wv[(p.wo * 2u + n * ${B}u + wbase + kt + kq) / 8u]; }
      Bs[row][shift ^ (kq / 4u)] = vec4<f32>(unpack2x16float(q.x), unpack2x16float(q.y));
      Bs[row][shift ^ (kq / 4u + 1u)] = vec4<f32>(unpack2x16float(q.z), unpack2x16float(q.w));
    }`,$=u>1?`y[(sp * p.rows + orow) * ${e}u + n] = v;`:`${r?"v += hf(p.bo + n);":""}
      v = ${Me(t,"v")};
      let o = p.yo + orow * ${e}u + n;
      ${Oe(n,`p.ro + orow * ${e}u + n`)}
      y[o] = v;`;return`
${A}
var<workgroup> As: array<array<vec4<f32>, 8>, ${i}>;
var<workgroup> Bs: array<array<vec4<f32>, 8>, 64>;
${N}
${Se}
${w}
@compute @workgroup_size(16, ${i/4})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  _ = &x; _ = &wv; _ = &y; _ = &r; _ = &st;
  ${z[l]}
  let tm = wid.y * ${i}u;
  ${Pe(l,"tm")}
  let tn = wid.x * 64u;
  let ph = wid.z / ${u}u;
  let sp = wid.z % ${u}u;
  let wbase = ${f?`ph * ${2*d}u`:"0u"};
  let li = lid.y * 16u + lid.x;
  let k0 = sp * ${S}u;
  let k1 = min(${s}u, k0 + ${S}u);
  var acc: array<vec4<f32>, 4>;
  for (var kt = k0; kt < k1; kt += 32u) {
    for (var e = 0u; e < 2u; e++) {
      let idx = li + e * ${i*4}u;
      let row = idx / 8u; let k4 = idx % 8u;
      As[row][k4] = loadA(tm + row, kt + k4 * 4u);
    }
    ${m}
    workgroupBarrier();
    if (lid.x * 4u < ${e}u) {
      for (var k4 = 0u; k4 < 8u; k4++) {
        let w = k4 ^ (lid.x & 7u);
        let a0 = As[lid.y][k4]; let a1 = As[lid.y + ${i/4}u][k4];
        let a2 = As[lid.y + ${i/2}u][k4]; let a3 = As[lid.y + ${3*i/4}u][k4];
        let b0 = Bs[lid.x * 4u][w]; let b1 = Bs[lid.x * 4u + 1u][w];
        let b2 = Bs[lid.x * 4u + 2u][w]; let b3 = Bs[lid.x * 4u + 3u][w];
        acc[0] += vec4<f32>(dot(a0, b0), dot(a0, b1), dot(a0, b2), dot(a0, b3));
        acc[1] += vec4<f32>(dot(a1, b0), dot(a1, b1), dot(a1, b2), dot(a1, b3));
        acc[2] += vec4<f32>(dot(a2, b0), dot(a2, b1), dot(a2, b2), dot(a2, b3));
        acc[3] += vec4<f32>(dot(a3, b0), dot(a3, b1), dot(a3, b2), dot(a3, b3));
      }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    let m = tm + lid.y + i * ${i/4}u;
    if (m >= p.M) { continue; }
    let orow = ${f?`(m * ${b}u + ph)`:"m"};
    for (var j = 0u; j < 4u; j++) {
      let n = tn + lid.x * 4u + j;
      if (n >= ${e}u) { continue; }
      var v = acc[i][j];
      ${$}
    }
  }
}`}function ct({N:s,splits:e,act:t="none",bias:r=!1,res:n="none",gate:o}){return`
${E(_.gemmReduce)}
@group(0) @binding(0) var<storage, read> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> st: array<u32>;
${N}
${Se}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  _ = &part; _ = &y; _ = &wv; _ = &r; _ = &st;
  ${z[o]}
  let i = gid.x;
  if (i >= p.rows * ${s}u) { return; }
  let n = i % ${s}u; let row = i / ${s}u;
  ${Pe(o,"row")}
  var v = 0.0;
  for (var s = 0u; s < ${e}u; s++) { v += part[(s * p.stride + row) * ${s}u + n]; }
  ${r?"v += hf(p.bo + n);":""}
  v = ${Me(t,"v")};
  let o = p.yo + i;
  ${Oe(n,"p.ro + i")}
  y[o] = v;
}`}function Ge(s){let r=s/16,n=Math.min(32,r),o=32/n,a=2*o;return{WG:128,R:2,U:r,LPR:n,RPP:o,RS:a,rowsPerGroup:128/32*a}}function lt({K:s,N:e,act:t="none",bias:r=!1,res:n="none",ln:o=null,combine:a=0,sg:i}){let{WG:u,R:c,U:l,LPR:f,RPP:h,RS:b}=Ge(s),d="p.xo / 4u",y=!o&&!a,x=o?`
  // one pass: sum and sum of squares (f32 is ample for 512 values of this size)
  var s1 = 0.0; var s2 = 0.0;
  for (var i = li; i < 128u; i += ${u}u) { let v = x[${d} + i]; s1 += v.x + v.y + v.z + v.w; s2 += dot(v, v); }
  ${i?`s1 = subgroupAdd(s1); s2 = subgroupAdd(s2);
  if ((li & 31u) == 0u) { lnr[li >> 5u] = vec2<f32>(s1, s2); }
  workgroupBarrier();`:`lnr[li] = vec2<f32>(s1, s2);
  workgroupBarrier();
  for (var s = ${u/2}u; s > 0u; s >>= 1u) { if (li < s) { lnr[li] += lnr[li + s]; } workgroupBarrier(); }`}
  var t = vec2<f32>(0.0);
  ${i?`for (var i = 0u; i < ${u/32}u; i++) { t += lnr[i]; }`:"t = lnr[0];"}
  let mean = t.x / 512.0;
  let inv = inverseSqrt(max(t.y / 512.0 - mean * mean, 0.0) + ${o.eps});
  for (var i = li; i < 128u; i += ${u}u) {
    var o = (x[${d} + i] - vec4<f32>(mean)) * inv;
    ${o.affine?"o = o * h4(p.lgo + i * 4u) + h4(p.lbo + i * 4u);":""}
    ${o.modulate?"o = o * (vec4<f32>(1.0) + md[p.so / 4u + i]) + md[p.ho / 4u + i];":""}
    xs[i] = o;
  }
  workgroupBarrier();`:a?`
  // part: [split][head] blocks of 66 floats: 64 dims, max, sum
  for (var i = li; i < 128u; i += ${u}u) {
    let h = i / 16u; let d = (i % 16u) * 4u;
    var mx = -1e30;
    for (var s = 0u; s < ${a}u; s++) { mx = max(mx, r[(s * 8u + h) * 66u + 64u]); }
    var num = vec4<f32>(0.0); var den = 0.0;
    for (var s = 0u; s < ${a}u; s++) {
      let b = (s * 8u + h) * 66u;
      let f = exp(r[b + 64u] - mx);
      num += vec4<f32>(r[b + d], r[b + d + 1u], r[b + d + 2u], r[b + d + 3u]) * f;
      den += r[b + 65u] * f;
    }
    xs[i] = num / den;
  }
  workgroupBarrier();`:"",w=y?"x":"xs";return`${i?"enable subgroups;":""}
${E(_.gemv)}
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<storage, read> r: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> gv: array<f32>;
@group(0) @binding(6) var<storage, read> md: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> st: array<u32>;
${y?"":"var<workgroup> xs: array<vec4<f32>, 128>;"}
${o?`var<workgroup> lnr: array<vec2<f32>, ${i?u/32:u}>;`:""}
${N}
${Se}
${i?Ut(f):`var<workgroup> r32: array<vec2<f32>, ${u}>;`}
@compute @workgroup_size(${u})
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &x; _ = &wv; _ = &y; _ = &r; _ = &gv; _ = &md; _ = &st;
  ${z.step}
  let lane = li & 31u;
  let ul = lane % ${f}u; let sub = lane / ${f}u;
  let n0 = (wid.x * ${u/32}u + (li >> 5u)) * ${b}u + sub;
  ${x}
  var acc: array<f32, ${c}>;
  for (var j = 0u; j < ${c}u; j++) {
    let n = n0 + j * ${h}u;
    if (n < ${e}u) {
      let wb = p.wo / 4u + n * ${l}u;
      for (var i = 0u; i < ${l/f}u; i++) {
        let u = ul + i * ${f}u;
        let q = wv[wb + u];
        let sc = hf(p.wso + n * ${s/K}u + (u * 16u) / ${K}u);
        let base = ${y?d+" + ":""}u * 4u;
        let a = dot(${w}[base], vec4<f32>(unpack4xI8(q.x))) + dot(${w}[base + 1u], vec4<f32>(unpack4xI8(q.y)))
              + dot(${w}[base + 2u], vec4<f32>(unpack4xI8(q.z))) + dot(${w}[base + 3u], vec4<f32>(unpack4xI8(q.w)));
        acc[j] += a * sc;
      }
    }
  }
  ${i?"":`r32[li] = vec2<f32>(acc[0], acc[1]); workgroupBarrier();
  for (var s = ${f/2}u; s > 0u; s >>= 1u) { if (ul < s) { r32[li] += r32[li + s]; } workgroupBarrier(); }
  `}for (var j = 0u; j < ${c}u; j++) {
    let tot = ${i?"sumSeg(acc[j], li)":"r32[li][j]"};
    let n = n0 + j * ${h}u;
    if (ul == 0u && n < ${e}u) {
      var v = tot${r?" + hf(p.bo + n)":""};
      v = ${Me(t,"v")};
      let o = p.yo + n;
      ${Oe(n,"p.ro + n")}
      y[o] = v;
    }
  }
}`}function ft({eps:s,threshold:e}){return`
${E(_.finishStep)}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> wv: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> lat: array<f32>;
@group(0) @binding(3) var<storage, read_write> lats: array<f32>;
@group(0) @binding(4) var<storage, read_write> st: array<u32>;
@group(0) @binding(5) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
var<workgroup> ended: u32;
${N}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  _ = &x; _ = &wv; _ = &lat; _ = &lats; _ = &st;
  // st is read_write here, so the gate goes through workgroup memory to stay uniform.
  if (li == 0u) { ended = select(0u, 1u, st[${G}] != 0u && st[${H}] >= st[${G}]); }
  if (workgroupUniformLoad(&ended) == 1u) { return; }
  let a = x[li]; let b2 = x[li + 256u];
  red[li] = a + b2; workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let mean = red[0] / 512.0; workgroupBarrier();
  red[li] = (a - mean) * (a - mean) + (b2 - mean) * (b2 - mean); workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let inv = inverseSqrt(red[0] / 512.0 + ${s}); workgroupBarrier();
  let c2 = li + 256u;
  red[li] = ((a - mean) * inv * hf(p.ngo + li) + hf(p.nbo + li)) * hf(p.ewo + li)
          + ((b2 - mean) * inv * hf(p.ngo + c2) + hf(p.nbo + c2)) * hf(p.ewo + c2);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  let f = st[${H}];
  if (li < 32u) { lats[f * 32u + li] = lat[li]; }
  let logit = red[0] + hf(p.ebo);
  workgroupBarrier();
  storageBarrier();
  if (li == 0u) {
    st[${le}] = st[${le}] + 1u; st[${H}] = f + 1u;
    if (st[${G}] == 0u && logit > ${e}) { st[${G}] = f + st[${Rt}] + 1u; }
  }
}`}function pt({splits:s,theta:e,sg:t,align:r}){let n=o=>`vec2<u32>(pack2x16float(${o}.xy), pack2x16float(${o}.zw))`;return`${t?"enable subgroups;":""}
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> kc: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> vc: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;
@group(0) @binding(4) var<storage, read> st: array<u32>;
${r?"@group(0) @binding(5) var<storage, read_write> al: array<f32>;":""}
fn kv(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }
var<workgroup> qf: array<f32, 64>;
var<workgroup> kf: array<f32, 64>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> pr: array<f32, 128>;
var<workgroup> red: array<f32, 128>;
var<workgroup> acc4: array<vec4<f32>, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  _ = &qkv; _ = &kc; _ = &vc; _ = &part; _ = &st;${r?" _ = &al;":""}
  ${z.step}
  let sp = wid.x; let h = wid.y;
  let pos = st[${le}];
  let hb = h * 64u;
  let n = pos + 1u;
  let per = (n + ${s-1}u) / ${s}u;
  let j0 = sp * per; let j1 = min(n, j0 + per);
  let own = pos >= j0 && pos < j1;
  if (li < 32u) {
    let ang = f32(pos) * pow(${e}, -f32(li) / 32.0);
    let c = cos(ang); let s = sin(ang);
    let q1 = qkv[hb + li]; let q2 = qkv[hb + li + 32u];
    qf[li] = (q1 * c - q2 * s) * 0.125; qf[li + 32u] = (q2 * c + q1 * s) * 0.125;
    if (own) {
      let k1 = qkv[512u + hb + li]; let k2 = qkv[512u + hb + li + 32u];
      kf[li] = k1 * c - k2 * s; kf[li + 32u] = k2 * c + k1 * s;
    }
  } else if (own && li < 48u) {
    let d = (li - 32u) * 4u;
    let vv = vec4<f32>(qkv[1024u + hb + d], qkv[1025u + hb + d], qkv[1026u + hb + d], qkv[1027u + hb + d]);
    vc[(pos * 512u + hb + d) / 4u] = ${n("vv")};
  }
  workgroupBarrier();
  if (own && li < 16u) { let k4 = vec4<f32>(kf[li * 4u], kf[li * 4u + 1u], kf[li * 4u + 2u], kf[li * 4u + 3u]); kc[(pos * 512u + hb) / 4u + li] = ${n("k4")}; }
  storageBarrier();
  workgroupBarrier();
  // scores: a lane group of 8 per key, each lane 8 dims
  let kk = li / 8u; let part8 = li % 8u;
  let qa = vec4<f32>(qf[part8 * 8u], qf[part8 * 8u + 1u], qf[part8 * 8u + 2u], qf[part8 * 8u + 3u]);
  let qb = vec4<f32>(qf[part8 * 8u + 4u], qf[part8 * 8u + 5u], qf[part8 * 8u + 6u], qf[part8 * 8u + 7u]);
  let cnt = j1 - min(j0, j1);
  for (var base = 0u; base < cnt; base += 16u) {
    let j = j0 + base + kk;
    var d = 0.0;
    if (base + kk < cnt) {
      let kb = (j * 512u + hb) / 4u + part8 * 2u;
      d = dot(qa, kv(kc[kb])) + dot(qb, kv(kc[kb + 1u]));
    }
    ${t?`d += subgroupShuffleXor(d, 4u); d += subgroupShuffleXor(d, 2u); d += subgroupShuffleXor(d, 1u);
    if (part8 == 0u && base + kk < cnt) { sc[base + kk] = d; }`:`pr[li] = d; workgroupBarrier();
    if (li < 16u && base + li < cnt) { var t = 0.0; for (var e = 0u; e < 8u; e++) { t += pr[li * 8u + e]; } sc[base + li] = t; }
    workgroupBarrier();`}
  }
  workgroupBarrier();
  var mx = -1e30;
  for (var j = li; j < cnt; j += 128u) { mx = max(mx, sc[j]); }
  red[li] = mx; workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { red[li] = max(red[li], red[li + s]); } workgroupBarrier(); }
  mx = red[0]; workgroupBarrier();
  var sum = 0.0;
  for (var j = li; j < cnt; j += 128u) {
    ${r?`let k = j0 + j - ${r.lo}u;
    if (h == ${r.head}u && j0 + j >= ${r.lo}u && k < st[${te}]) { al[st[${H}] * ${r.width}u + k] = sc[j]; }`:""}
    let e = exp(sc[j] - mx); sc[j] = e; sum += e;
  }
  red[li] = sum; workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (li < s) { red[li] += red[li + s]; } workgroupBarrier(); }
  sum = red[0];
  // values: 16 lanes over the head's 64 dims (vec4), 8 key groups
  let dv = li % 16u; let g = li / 16u;
  var a = vec4<f32>(0.0);
  for (var j = g; j < cnt; j += 8u) { a += sc[j] * kv(vc[((j0 + j) * 512u + hb) / 4u + dv]); }
  acc4[li] = a; workgroupBarrier();
  let pb = (sp * 8u + h) * 66u;
  if (li < 16u) {
    var t = vec4<f32>(0.0);
    for (var e = 0u; e < 8u; e++) { t += acc4[e * 16u + li]; }
    part[pb + li * 4u] = t.x; part[pb + li * 4u + 1u] = t.y; part[pb + li * 4u + 2u] = t.z; part[pb + li * 4u + 3u] = t.w;
  }
  if (li == 0u) { part[pb + 64u] = select(mx, -1e30, j1 <= j0); part[pb + 65u] = sum; }
}`}function dt({lo:s,head:e}){return`
@group(0) @binding(0) var<storage, read> qb: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> kc: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> al: array<f32>;
@group(0) @binding(3) var<storage, read> st: array<u32>;
fn kv(u: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(u.x), unpack2x16float(u.y)); }
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  _ = &qb; _ = &kc; _ = &al; _ = &st;
  let m = st[${le}] - ${s}u;
  for (var i = li; i < st[${te}]; i += 256u) {
    var d = 0.0;
    for (var e = 0u; e < 16u; e++) { d += dot(qb[m * 128u + ${e*16}u + e] * 0.125, kv(kc[(${s}u + i) * 128u + ${e*16}u + e])); }
    al[i] = d;
  }
}`}var Et=128,jt=64,qe=8,Tt=4,ht=1,zt=4,gt=7.5*2**20;function Lt(s,e){let t=s.beginComputePass();for(let r of e)t.setPipeline(r.pipe.pipeline),t.setBindGroup(0,r.bindGroup),t.dispatchWorkgroups(r.groups[0],r.groups[1],r.groups[2]);t.end()}function Ct(s,e){let t=[...e.matchAll(/@binding\((\d+)\) var<(storage|uniform)(?:, (read_write|read))?>/g)].map(([,r,n,o])=>({binding:Number(r),visibility:zt,buffer:{type:n==="uniform"?"uniform":o==="read_write"?"storage":"read-only-storage"}}));return s.createBindGroupLayout({entries:t})}function mt(s,e,t){return e===t?{res:`${s}_y`,rbuf:void 0}:{res:s,rbuf:e}}var Ue=class{buf;ready=null;constructor(e,t){this.buf=e.createBuffer({size:t,usage:qe|ht})}map(){return this.ready??=this.buf.mapAsync(ht)}range(){return this.buf.getMappedRange()}unmap(){this.buf.mapState!=="unmapped"&&this.buf.unmap(),this.ready=null}},Fe=class{device;enc;constructor(e){this.device=e,this.enc=e.createCommandEncoder()}run(e){e.length&&Lt(this.enc,e)}copy(e,t,r,n,o){this.enc.copyBufferToBuffer(e,t,r,n,o)}clear(e,t,r){this.enc.clearBuffer(e,t,r)}read(e,t,r,n,o){this.enc.copyBufferToBuffer(e,t,r.buf,n,o)}submit(){this.device.queue.submit([this.enc.finish()])}},fe=class{device;weights;state;depth=2;kvBytes=2;zero;sg;tensors;pipes=new Map;compiling=[];scratchBuf=null;constructor(e,t,r){this.device=e,this.tensors=t.tensors,this.sg=r,this.weights=this.buffer(t.blob.byteLength,t.blob),this.state=this.buffer(32),this.zero=this.buffer(256)}buffer(e,t){let r=this.device.createBuffer({size:Math.max(256,Math.ceil(e/256)*256),usage:Et|qe|Tt});return t&&this.write(r,0,t),r}write(e,t,r){this.device.queue.writeBuffer(e,t,r.buffer,r.byteOffset,r.byteLength)}encoder(){return new Fe(this.device)}staging(e){return new Ue(this.device,e)}u(e,t){let r=t,n=new Uint32Array(Math.max(4,Math.ceil(e.length/4)*4));e.forEach((a,i)=>n[i]=r[a]??0);let o=this.device.createBuffer({size:n.byteLength,usage:jt|qe});return this.device.queue.writeBuffer(o,0,n),o}tensor(e){let t=this.tensors[e];if(!t)throw new Error(`No tensor ${e}`);return t}half(e){let t=this.tensor(e);if(t.scales!==void 0)throw new Error(`${e} is int8`);return t.offset/2}words(e){let t=this.tensor(e);return{wo:t.offset/4,wso:t.scales===void 0?0:t.scales/2,q8:t.scales!==void 0}}q8(e){let t=this.words(e);if(!t.q8)throw new Error(`${e} is not int8`);return t}async ready(){for(;this.compiling.length;)await Promise.all(this.compiling.splice(0))}op(e,t,r){let n=this.pipes.get(e);if(!n){let a=Ct(this.device,e),i={layout:a,pipeline:null};this.compiling.push(this.device.createComputePipelineAsync({layout:this.device.createPipelineLayout({bindGroupLayouts:[a]}),compute:{module:this.device.createShaderModule({code:e}),entryPoint:"main"}}).then(u=>{i.pipeline=u})),this.pipes.set(e,i),n=i}let o=this.device.createBindGroup({layout:n.layout,entries:t.map((a,i)=>({binding:i,resource:a instanceof GPUBuffer?{buffer:a}:a}))});return{pipe:n,bindGroup:o,groups:r}}scratch(e){if(e>gt)throw new Error(`Split-K partials of ${e} bytes`);return this.scratchBuf??=this.buffer(gt),{buffer:this.scratchBuf,offset:0,size:Math.ceil(e/256)*256}}gemv(e,t,r,n){let{ln:o,combine:a}=n,{res:i,rbuf:u}=mt(n.res??"none",n.rbuf,r),c=this.q8(t),l=lt({K:n.K,N:n.N,act:n.act,bias:!!n.bias,res:i,combine:a?.splits,ln:o&&{affine:!!o.w,modulate:!!o.mod,eps:o.eps},sg:this.sg}),f=this.u(_.gemv,{xo:n.xo,go:n.go,so:o?.so,ho:o?.ho,wo:c.wo,bo:n.bias?this.half(n.bias):0,vo:n.vname?this.half(n.vname):0,lgo:o?.w?this.half(o.w):0,lbo:o?.b?this.half(o.b):0,wso:c.wso});return this.op(l,[e??this.zero,this.weights,r,a?.parts??u??this.zero,f,n.gbuf??this.zero,o?.mod??this.zero,this.state],[Math.ceil(n.N/Ge(n.K).rowsPerGroup),1,1])}gemm(e,t,r,n){let{M:o,K:a,N:i,load:u="linear",conv:c,yo:l=0,ro:f=0,gate:h}=n,{res:b,rbuf:d}=mt(n.res??"none",n.rbuf,r),y=this.words(t),x=u==="convT"?c.stride:1,w=o===16?16:32,A=Math.ceil(i/64)*Math.min(4,Math.ceil(o/64))*x,S=Math.max(1,Math.min(Math.floor(160/A),Math.floor(a/128))),B=[Math.ceil(i/64),Math.ceil(o/w),x*S],m=n.bias?this.half(n.bias):0,$={tile:w,K:a,N:i,load:u,conv:c,q8:y.q8,gate:h},M=_.gemm,g=h==="chunk"?n.rowsPerFrame??16:0;if(S===1){let k=Re({...$,act:n.act,bias:!!n.bias,res:b});return[this.op(k,[e,this.weights,r,d??this.zero,this.u(M,{M:o,per:g,yo:l,ro:f,wo:y.wo,bo:m,wso:y.wso}),this.state],B)]}let P=o*x,U=this.scratch(S*P*i*4);return[this.op(Re({...$,splits:S}),[e,this.weights,U,this.zero,this.u(M,{M:o,per:g,rows:P,wo:y.wo,wso:y.wso}),this.state],B),this.op(ct({N:i,splits:S,act:n.act,bias:!!n.bias,res:b,gate:h}),[U,r,this.weights,d??this.zero,this.u(_.gemmReduce,{rows:P,yo:l,ro:f,stride:P,bo:m,per:g*x}),this.state],[Math.ceil(P*i/256),1,1])]}layernorm(e,t,r,n,o,a,i){return this.op(tt({eps:a,gate:i}),[e,t,this.weights,this.u(_.layernorm,{go:this.half(n),bo:this.half(o)}),this.state],[r,1,1])}ropeKV(e,t,r,n,o,a){return this.op(nt({theta:a.theta,cache:a.cache}),[e,t,r,n,this.state,this.u(_.rows,o)],[o.rows,1,1])}attention(e,t,r,n,o,a){return this.op(ot({cache:a.cache}),[e,t,r,n,this.state,this.u(_.attention,{...o,text:+(a.gate==="text")})],[Math.ceil(o.rows/16),8,1])}attnStep(e,t,r,n,o){let a=pt({splits:o.splits,theta:o.theta,sg:this.sg,align:o.align?.at}),i=[e,t,r,n,this.state];return this.op(a,o.align?[...i,o.align.buf]:i,[o.splits,8,1])}alignRow(e,t,r,n){return this.op(dt(n),[e,t,r,this.state],[1,1,1])}embedRows(e,t,r,n){let o=this.q8("embed");return this.op(st(n),[e,this.weights,t,this.u(_.embedRows,{eo:o.wo,eso:o.wso,bo:this.half("bos_embed")})],[r*512/256,1,1])}noise(e){return this.op(at(),[e,this.state],[1,1,1])}finishStep(e,t,r,n){return this.op(ft(n),[e,this.weights,t,r,this.state,this.u(_.finishStep,{ewo:this.half("eos.w"),ebo:this.half("eos.b"),ngo:this.half("norm.w"),nbo:this.half("norm.b")})],[1,1,1])}upsample(e,t,r){let n=this.q8("up");return this.op(it(),[e,this.weights,t,this.u(_.upsample,{T:r,wo:n.wo,wso:n.wso,mo:this.half("lat_mean"),so:this.half("lat_std")}),this.state],[r*512/256,1,1])}shiftRows(e,t){return this.op(ut(e),[...e.map(r=>r.buf),this.u(_.shiftRows,{T:t})],[Math.ceil(e.reduce((r,n)=>r+n.ctx*n.ch,0)/256),1,1])}};var Nt=new Set([".",",","!","?",";",":",")",'"',"'"]);function Ee(s){let e=[];return s.forEach((t,r)=>{let n=t.replaceAll("\u2581",""),o=!t.startsWith("\u2581")||!!n&&[...n].every(a=>Nt.has(a));e.length&&o?(e.at(-1).text+=n,e.at(-1).to=r+1):e.push({text:n,from:r,to:r+1})}),e.filter(t=>t.text)}var pe=class{pieces;ranges;onWord;lag;raw=[];pos=[];loud=[];samples=0;partial=new Float32Array(240);partialAt=0;t=0;starts;at=[];emitted=0;ended=!1;constructor(e,t,r){this.pieces=e,this.lag=t,this.ranges=Ee(e),this.onWord=r,this.starts=Array.from({length:e.length},()=>null)}addRows(e){let t=this.pieces.length;for(let r=0;r+t<=e.length;r+=t){let n=e.subarray(r,r+t),o=0;for(let u=1;u<t;u++)n[u]>n[o]&&(o=u);let a=0,i=0;for(let u=Math.max(0,o-2);u<=Math.min(t-1,o+2);u++){let c=Math.exp(n[u]-n[o]);a+=c*u,i+=c}this.raw.push(a/i),this.settle()}this.advance()}addAudio(e){for(let t=0;t<e.length;t++)if(this.partial[this.partialAt++]=e[t],this.partialAt===240){let r=0;for(let n=0;n<240;n++)r+=this.partial[n]*this.partial[n];this.loud.push(20*Math.log10(Math.sqrt(r/240)+1e-9)),this.partialAt=0}this.samples+=e.length,this.advance()}finish(){return this.ended=!0,this.raw.length?(this.settle(),this.advance(),{tokens:this.pieces.map((t,r)=>this.token(r)),words:this.ranges.map(t=>this.word(t))}):{tokens:[],words:[]}}get end(){return this.samples/24e3}settle(){let{raw:e,pos:t}=this;for(!t.length&&(e.length>=2||this.ended&&e.length)&&t.push(e.length>1?Math.min(e[0],e[1]):e[0]);t.length&&t.length<e.length;)t.push(Math.max(e[t.length],t[t.length-1]))}posAt(e){let{pos:t}=this,r=(e-.08/2)/.08-this.lag;if(!t.length)return null;if(r<=0)return t[0];if(this.ended&&r>=t.length-1)return t[t.length-1];let n=Math.floor(r);return n+1>=t.length?null:t[n]*(1-(r-n))+t[n+1]*(r-n)}advance(){let e=this.pieces.length;if(!(!e||!this.raw.length)){for(;this.t<=this.end;this.t+=.005){let t=this.posAt(this.t);if(t===null)break;let r=Math.round(t);for(let n=0;n<=r&&n<e;n++)this.starts[n]??=this.t}for(;this.at.length<e;){let t=this.at.length,r=this.starts[t];if(r===null&&!this.ended)break;let n=r??this.end,o=Math.floor(n*100);for(;o<this.loud.length&&this.loud[o]<-45;)o++;if(o>=this.loud.length&&!this.ended)break;this.at.push(Math.max(n,o/100,t?this.at[t-1]:0))}for(;this.emitted<this.ranges.length;){let t=this.ranges[this.emitted];if(!(this.ended||t.to<this.at.length))break;this.onWord?.(this.word(t)),this.emitted++}}}token(e){return{text:this.pieces[e].replaceAll("\u2581",""),start:this.at[e],end:e+1<this.pieces.length?this.at[e+1]:this.end}}word(e){let t=Array.from({length:e.to-e.from},(r,n)=>this.token(e.from+n));return{text:e.text,start:t[0].start,end:t.at(-1).end,tokens:t}}};var It=/^<0x([0-9A-F]{2})>$/,de=class{pieces;score=new Map;byte=new Map;maxLen;unk;norm;constructor(e){let t=e.model.vocab;this.pieces=t.map(o=>o[0]),t.forEach(([o,a],i)=>{let u=It.exec(o);u?this.byte.set(Number.parseInt(u[1],16),i):this.score.set(o,[i,a])}),this.maxLen=Math.max(...this.pieces.map(o=>o.length)),this.unk=e.model.unk_id??0;let r=e.normalizer,n=r?r.type==="Sequence"?r.normalizers:[r]:[];this.norm=n.map(o=>{switch(o.type){case"Replace":{let a=o.pattern.Regex!==void 0?new RegExp(o.pattern.Regex.replaceAll(/\\x\{([0-9A-Fa-f]+)\}/g,"\\u{$1}"),"gu"):new RegExp((o.pattern.String??"").replaceAll(/[.*+?^${}()|[\]\\]/g,"\\$&"),"gu");return i=>i.replaceAll(a,o.content)}case"Strip":return a=>o.strip_left&&o.strip_right?a.trim():o.strip_left?a.trimStart():a.trimEnd();case"Prepend":return a=>a&&o.prepend+a}})}normalize(e){return this.norm.reduce((t,r)=>r(t),e)}encode(e){let t=this.normalize(e).replaceAll(" ","\u2581");t.startsWith("\u2581")||(t="\u2581"+t);let r=[];for(let n of t.split(/(?=▁)/u))n&&r.push(...this.word(n));return r}word(e){let t=Array.from(e),r=t.length,n=new Float64Array(r+1).fill(-1/0),o=new Int32Array(r+1),a=new Int32Array(r+1);n[0]=0;for(let u=0;u<r;u++){if(n[u]===-1/0)continue;let c="";for(let l=u;l<Math.min(r,u+this.maxLen);l++){c+=t[l];let f=this.score.get(c);f&&n[u]+f[1]>n[l+1]&&(n[l+1]=n[u]+f[1],o[l+1]=u,a[l+1]=f[0])}n[u]-100>n[u+1]&&(n[u+1]=n[u]-100,o[u+1]=u,a[u+1]=-1)}let i=[];for(let u=r;u>0;u=o[u])a[u]>=0?i.push([a[u]]):i.push([...new TextEncoder().encode(t[u-1])].map(c=>this.byte.get(c)??this.unk));return i.reverse().flat()}};async function Kt(s,e,t){let r=Wt(s),n=await s.requestDevice({requiredFeatures:r?["subgroups"]:[]});try{let o=Le(e),a=new ce(new fe(n,o,r),Ce(o),t);return await a.ready(),{engine:a,backend:{name:"webgpu"},lost:n.lost,close:async()=>n.destroy()}}catch(o){throw n.destroy(),o}}async function Dt(s,e,t){let{CpuEngine:r}=await import("./cpu/remote-FARMKLCM.js"),n=await r.start(s,e,t);return{engine:n,backend:{name:"cpu",threads:n.threads,simd:n.simd},lost:n.lost,close:()=>n.close()}}function Vt(s,e){if(e(s)<=R)return[s];let t=[],r="",n=o=>{if(r&&e(r+o)>R&&(t.push(r),r=""),e(o)<=R)r+=o;else if(/\s/.test(o.trim()))for(let a of o.split(/(?<=\s)/))n(a);else for(let a=0;a<o.length;a+=32)n(o.slice(a,a+32))};for(let o of s.match(/[^.!?]+(?:[.!?]+|$)\s*/g)??[s])n(o);return r&&t.push(r),t.map(o=>o.trim()).filter(Boolean)}var vt=class s{runtime;engine;tokenizer;catalog;lag;closed=!1;lost;backend;defaultVoice;constructor(e,t,r,n){this.runtime=n,this.engine=n.engine,this.lost=n.lost,this.backend=n.backend,this.tokenizer=t,this.catalog=r,this.lag=e.align.lag,this.defaultVoice=we[e.languages[0]]}static async load({model:e=We,progress:t,backend:r="auto",threads:n}={}){if(!Object.hasOwn(re,e))throw new Error("Unsupported model in this build: "+e);let o=re[e],a=navigator.gpu,i=r==="cpu"?null:await a?.requestAdapter({powerPreference:"high-performance"}).catch(()=>null);if(!i&&r==="webgpu")throw new Error("This browser has no WebGPU.");let[{buffer:u,stored:c},l,f]=await Promise.all([ye(o.weights,t),ne(o.tokenizer).then(b=>new de(JSON.parse(new TextDecoder().decode(b)))),ne(be).then(b=>new TextDecoder().decode(b).split(`
`).filter(Boolean).map(d=>JSON.parse(d)).filter(d=>o.languages.includes(d.language)).map(d=>({name:d.name,id:d.voice_id,language:d.language,locale:d.locale,gender:d.gender,description:d.description})))]);i||await c;let h=i?await Kt(i,u,o.align):await Dt(u,o.align,n??Math.min(8,navigator.hardwareConcurrency||1));return await c,new s(o,l,f,h)}async close(){this.closed||(this.closed=!0,await this.runtime.close())}get voices(){return this.catalog}words(e){return this.parts(e).flatMap(t=>{let r=this.tokenizer.encode(t).map(n=>this.tokenizer.pieces[n]);return Ee(r).map(n=>({text:n.text,tokens:r.slice(n.from,n.to).map(o=>o.replaceAll("\u2581",""))}))})}parts(e){return Vt(e,t=>this.tokenizer.encode(t).length)}async speak(e,t={}){if(this.closed)throw new Error("This model is closed.");let{voice:r=this.defaultVoice,speed:n=1,seed:o=1,onAudio:a,onWord:i,signal:u}=t,c=this.catalog.find(y=>y.name===r||y.id===r);if(!c)throw new Error(`No voice ${r}`);let l=this.engine.hasVoice(c.id)?void 0:Ne(await ne(ve(c.id))),f=[],h=[],b=[],d=0;for(let[y,x]of this.parts(e).entries()){u?.throwIfAborted();let w=this.tokenizer.encode(x),A=g=>({...g,start:g.start+d,end:g.end+d}),S=g=>({...A(g),tokens:g.tokens.map(A)}),B=new pe(w.map(g=>this.tokenizer.pieces[g]),this.lag,i&&(g=>i(S(g)))),m=await this.engine.synthesize(w,c.id,{seed:o+y,words:x.split(/\s+/).filter(Boolean).length,pace:je(n),latents:l,onRows:g=>B.addRows(g),onChunk:g=>{B.addAudio(g),a?.(g)},cancelled:()=>!!u?.aborted});u?.throwIfAborted();let $=wt(m.chunks),M=B.finish();h.push(...M.words.map(S)),b.push(...M.tokens.map(A)),f.push($),d+=$.length/24e3}return{audio:wt(f),sampleRate:24e3,words:h,tokens:b}}};function wt(s){let e=new Float32Array(s.reduce((r,n)=>r+n.length,0)),t=0;for(let r of s)e.set(r,t),t+=r.length;return e}function Wt(s){let e=s.info;return s.features.has("subgroups")&&e.subgroupMinSize===32&&e.subgroupMaxSize===32}export{we as DEFAULT_VOICE,re as MODELS,vt as Phonon,R as TEXT_MAX};
