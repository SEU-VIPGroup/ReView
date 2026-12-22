(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const names = {can:'Can',lift:'Lift',square:'Square',pull:'PullCube',push:'PushCube',roll_ball:'RollBall'};
  const policies = {DP:'Diffusion Policy',ACT:'ACT',SmolVLA:'SmolVLA','pi0.5':'π0.5'};
  const bounds = [0,3,5,7,10,14,18];
  const interval = i => bounds[i]+'–'+bounds[i+1];
  const methods = {nominal:'Original camera', no_adapt:'No adaptation', review:'ReView'};
  const colors = {nominal:'var(--ink)', no_adapt:'var(--drift)', review:'var(--view)'};
  const pct = v => v.toFixed(1)+'%';
  const mean = a => a.reduce((s,v) => s+v,0)/a.length;
  function tabs(id, keys, select) {
    const group = $(id);
    for (const key of keys) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = names[key] || key;
      button.onclick = () => {
        for (const b of group.children) b.setAttribute('aria-pressed',b===button);
        select(key);
      };
      group.append(button);
    }
    group.firstChild.click();
  }
  function visible(element, onChange) {
    new IntersectionObserver(([e]) => onChange(e.isIntersecting),{threshold:0.25}).observe(element);
  }
  function bars(values) {
    return Object.entries(values).map(([method,x]) =>
      '<div class="row"><span>'+methods[method]+'</span><i style="--v:'+x+';--k:'+colors[method]+'"></i><b>'+pct(x)+'</b></div>'
    ).join('');
  }

  function rollouts() {
    // Both runs are part of each decoded frame. Seeking, stalls and speed
    // changes therefore affect exactly the same time step on both sides.
    const video = $('pairVideo'), seek = $('seek'), btn = $('pause'), speed = $('speed');
    const format = video.canPlayType('video/mp4; codecs="avc1.64001F"') ? 'mp4' : 'webm';
    let active = false, autoplay = !reduced.matches, raf;
    function progress() {
      if (!Number.isFinite(video.duration)) return;
      seek.value = Math.round(1000*video.currentTime/video.duration);
      $('time').textContent = video.currentTime.toFixed(1)+' / '+video.duration.toFixed(1)+' s';
      seek.setAttribute('aria-valuetext',$('time').textContent);
    }
    function tick() {
      progress();
      if (!video.paused) raf = requestAnimationFrame(tick);
    }
    function play() {
      if (video.ended) video.currentTime = 0;
      video.play().catch(() => {if (video.paused) btn.textContent='Play';});
    }
    function sync() {
      if (autoplay && active && !document.hidden && !video.ended) play();
      else video.pause();
    }
    video.onplaying = () => {
      btn.textContent='Pause';
      cancelAnimationFrame(raf);
      tick();
    };
    video.onpause = () => {
      cancelAnimationFrame(raf);
      btn.textContent=video.ended?'Replay':'Play';
      progress();
    };
    video.onended=()=>{btn.textContent='Replay';};
    video.onloadedmetadata = video.onseeked = progress;
    btn.onclick = () => {
      autoplay = video.paused;
      if (autoplay) play(); else video.pause();
    };
    speed.onclick = () => {
      const rate = video.playbackRate===1 ? .5 : video.playbackRate===.5 ? 2 : 1;
      video.playbackRate = video.defaultPlaybackRate = rate;
      speed.textContent = rate+'×';
    };
    function jump(t) {
      autoplay = false;
      video.pause();
      video.currentTime = Math.max(0, Math.min(video.duration,t));
      progress();
    }
    seek.oninput = () => {
      if (Number.isFinite(video.duration)) jump(video.duration*seek.value/1000);
    };
    seek.onkeydown = e => {
      if (['ArrowLeft','ArrowRight'].includes(e.key) && Number.isFinite(video.duration)) {
        e.preventDefault();
        jump(video.currentTime+(e.key==='ArrowLeft'?-1:1)/30);
      }
    };
    tabs('rolltabs',['can','lift','pull'], task => {
      const {no_adapt,review} = DATA.roll[task];
      video.pause();
      video.muted = true;
      video.src = 'media/'+task+'-pair.'+format;
      video.setAttribute('aria-label',names[task]+' without adaptation on the left, with ReView on the right');
      $('rollnote').textContent = 'Diffusion Policy at L2 (5–7 cm and 5–7°). On this camera, success rises from '+
        no_adapt.cam.join('/')+' to '+review.cam.join('/')+' trials. Across all five cameras, it rises from '+
        no_adapt.all.join('/')+' to '+review.all.join('/')+'.';
      seek.value=0;
      $('time').textContent='0.0 s';
      autoplay = !reduced.matches;
      sync();
    });
    visible(video, inView => {active=inView; sync();});
    document.addEventListener('visibilitychange',sync);
  }

  function method() {
    const read = s => Uint8Array.from(atob(s),x => x.charCodeAt(0));
    const {n,H,keys,loss} = FIT, feat=read(FIT.feat), err=read(FIT.err);
    const image = $('fitview').firstElementChild, slider = $('step'), play = $('play');
    const cool = [[15,19,30],[33,70,105],[10,141,163],[106,215,221],[248,252,217]];
    const heat = [[27,20,31],[89,32,64],[185,49,62],[253,132,69],[255,248,178]];
    function paint(id,values,index,palette) {
      const ctx = $(id).getContext('2d'), im = ctx.createImageData(n,n);
      for (let i=0; i<n*n; i++) {
        const t = values[index*n*n+i]/255*4, j=Math.min(3,Math.floor(t));
        for (let c=0;c<3;c++) im.data[4*i+c] = palette[j][c]*(1-t+j)+palette[j+1][c]*(t-j);
        im.data[4*i+3]=255;
      }
      ctx.putImageData(im,0,0);
    }
    paint('fb',read(FIT.src),0,cool);
    const lo=Math.min(...loss), hi=Math.max(...loss);
    const points=loss.map((v,i) => (i*5)+','+(100-96*(v-lo)/(hi-lo)).toFixed(2));
    const chart=$('losschart');
    chart.setAttribute('viewBox','0 0 1000 106');
    chart.setAttribute('preserveAspectRatio','none');
    chart.innerHTML='<polyline fill="none" stroke="#706a63" stroke-width="2" vector-effect="non-scaling-stroke" points="'+points.join(' ')+'"/>'+
      '<polyline fill="none" stroke="var(--sky)" stroke-width="2.5" vector-effect="non-scaling-stroke"/>'+
      '<path fill="none" stroke="white" stroke-dasharray="3 4" vector-effect="non-scaling-stroke"/>';
    function draw(i) {
      const k=keys.indexOf(Math.round(i/4)*4);
      displayWarp(image,H[i],$('fitview').clientWidth/2);
      paint('fa',feat,k,cool); paint('fc',err,k,heat);
      slider.value=i;
      $('stepout').innerHTML='<b>Step '+i+' / 200</b>Loss '+loss[i].toFixed(4);
      chart.children[1].setAttribute('points',points.slice(0,i+1).join(' '));
      chart.children[2].setAttribute('d','M'+i*5+' 0v106');
    }
    let frame;
    function pause() {
      cancelAnimationFrame(frame); frame=null;
      play.textContent=+slider.value===200?'Replay':'Play';
    }
    slider.oninput = () => {pause();draw(+slider.value);};
    play.onclick = () => {
      if (frame) return pause();
      play.textContent='Pause';
      const start=performance.now()-(+slider.value%200)*40;
      function tick(t) {
        const i=Math.max(0,Math.min(200,Math.floor((t-start)/40)));
        if (+slider.value!==i) draw(i);
        if (i===200) pause(); else frame=requestAnimationFrame(tick);
      }
      frame=requestAnimationFrame(tick);
    };
    new ResizeObserver(() => draw(+slider.value)).observe($('fitview'));
    visible($('step'), on => {if (!on) pause();});
    draw(0);
  }

  function explorer() {
    const level=$('level'), wipe=$('wipe');
    let task;
    function update() {
      const i=+level.value, band=interval(i), data=DATA.levels[task];
      const base='media/'+task+'-L'+i+'-';
      // Camera 17 fails the geometry check in two of the recorded L5 examples.
      const rejected=i===5 && (task==='lift' || task==='square');
      document.querySelector('.tag.r').textContent=rejected?'Rejected fit':'Corrected';
      $('cb').alt=rejected?'Warp rejected by the geometry check':'Corrected view';
      $('rejected').hidden=!rejected;
      $('ca').src=base+'drifted.webp'; $('cb').src=base+'corrected.webp';
      $('cn').src='media/'+task+'-nominal.webp';
      $('lvlname').textContent=band+' cm and '+band+'°';
      level.setAttribute('aria-valuetext','L'+i+', '+$('lvlname').textContent);
      $('ticks').innerHTML=bounds.slice(0,-1).map((_,j)=>'<span class="'+(j===i?'active':'')+'">L'+j+'</span>').join('');
      const before=data.no_adapt[i], after=data.review[i], delta=after-before;
      $('lvlbars').innerHTML=bars({no_adapt:before,review:after});
      $('lvlnote').textContent=delta===0 ? 'Neither method solves Square at this drift level. A warp cannot restore objects that have left the frame.' :
        'On '+names[task]+', ReView '+(delta>0?'raises':'lowers')+' success by '+Math.abs(delta).toFixed(1)+' percentage points. With the original camera, success is '+pct(DATA.nominal[task])+'.';
    }
    level.oninput=update;
    wipe.oninput=()=>{
      const val=+wipe.value;
      $('compare').style.setProperty('--x',val+'%');
      document.querySelector('.tag.l').hidden=val<27;
      document.querySelector('.tag.r').hidden=val>70;
    };
    tabs('tasktabs',['can','lift','square'], t=>{task=t;update();});
  }

  function results() {
    const sets={All:Object.keys(names),robomimic:['square','lift','can'],ManiSkill:['pull','push','roll_ball']};
    // Macro-average tasks so ManiSkill's 50 trials per camera and robomimic's
    // 25 trials per camera carry equal weight in the combined view.
    function chart(title,data) {
      const fig=document.createElement('figure');
      const x=i=>40+64*i, y=v=>194-v*1.82;
      const value=(method,i)=>method==='nominal'?data.nominal:data[method][i];
      const label=i=>'L'+i+' · '+interval(i)+' cm / '+interval(i)+'°';
      let svg='';
      for (const p of [0,25,50,75,100]) {
        svg+='<path stroke="#dfdcd7" d="M34 '+y(p)+'H242"/><text x="28" text-anchor="end" y="'+(y(p)+5)+'">'+p+'</text>';
      }
      svg+='<path stroke="var(--ink)" stroke-dasharray="5 4" stroke-width="1.5" d="M34 '+y(data.nominal)+'H242"/>';
      for (const m of ['no_adapt','review']) {
        const points=data[m].map((v,i)=>x(i)+','+y(v)).join(' ');
        svg+='<polyline points="'+points+'" stroke="'+colors[m]+'" stroke-width="3" fill="none"/>';
        data[m].forEach((v,i)=>{svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="4.6" fill="'+colors[m]+'" stroke="white" stroke-width="1.4"/>';});
      }
      for(let i=0;i<4;i++){
        const title=label(i)+'. '+Object.keys(methods).map(m=>methods[m]+' '+pct(value(m,i))).join(', ');
        svg+='<text x="'+x(i)+'" y="219" text-anchor="middle">L'+i+'</text>'+
          '<rect data-level="'+i+'" tabindex="0" role="img" aria-label="'+title+'" x="'+(x(i)-30)+'" y="0" width="60" height="224" fill="transparent"/>';
      }
      const gain = mean(data.review)-mean(data.no_adapt);
      fig.innerHTML='<div class="charts-title"><h3>'+title+'</h3><span class="stat">'+(gain>0?'+':'')+gain.toFixed(1)+' pp</span></div>'+
        '<svg viewBox="0 0 252 228" role="group" aria-label="'+title+' success rates">'+svg+'</svg>'+
        '<div class="tip" hidden></div>';
      const tip=fig.lastElementChild;
      for(const rect of fig.querySelectorAll('rect')) {
        const i=+rect.dataset.level;
        function show() {
          tip.innerHTML='<b>'+label(i)+'</b><span class="blue">ReView '+pct(value('review',i))+'</span>'+
            '<span class="red">No adaptation '+pct(value('no_adapt',i))+'</span>Original '+pct(data.nominal);
          tip.hidden=false;
          tip.style.left=Math.max(0,Math.min(fig.clientWidth-tip.offsetWidth,x(i)*fig.clientWidth/252-tip.offsetWidth/2))+'px';
          tip.style.top=(value('review',i)>55?'48%':'12%');
        }
        rect.onfocus=rect.onpointerenter=rect.onclick=show;
        rect.onblur=rect.onpointerleave=()=>{tip.hidden=true;};
        rect.onkeydown=e=>{if(e.key==='Escape') tip.hidden=true;};
      }
      return fig;
    }
    tabs('simtabs',Object.keys(sets),set=>{
      const tasks=sets[set];
      $('charts').replaceChildren();
      let table='<thead><tr><th>Task</th><th>Original</th><th>No adaptation</th><th>ReView</th><th>Change (pp)</th></tr></thead><tbody>';
      for(const [key,title] of Object.entries(policies)){
        const policy=DATA.results[key], stats={nominal:mean(tasks.map(t=>policy[t].nominal))};
        for(const method of ['no_adapt','review']) stats[method]=[0,1,2,3].map(i=>mean(tasks.map(t=>policy[t][method][i])));
        $('charts').append(chart(title,stats));
        table+='<tr class="g"><td colspan="5">'+title+'</td></tr>';
        for(const t of tasks){
          const row=policy[t], a=mean(row.no_adapt), b=mean(row.review);
          table+='<tr><th scope="row">'+names[t]+'</th><td>'+pct(row.nominal)+'</td><td>'+pct(a)+'</td><td>'+pct(b)+'</td><td>'+(b>a?'+':'')+(b-a).toFixed(1)+'</td></tr>';
        }
      }
      $('table').innerHTML=table+'</tbody>';
      $('chartnote').textContent='Success (%) averaged equally over '+tasks.length+' tasks. Gains in percentage points (pp) average all four levels. L0, L1, L2 and L3 cover 0–3, 3–5, 5–7 and 7–10 cm of translation and the same ranges in degrees of rotation. Select a point for exact rates.';
    });
  }

  function geometry() {
    // L2 regional errors from the paper's ManiSkill geometry appendix. The
    // markers use the fingertip and cube in the 900 px nominal rendering.
    const rows=[
      ['nominal','Training view',0,0,100],
      ['displaced','Moved camera',13.5,12.9,57.9],
      ['oracle','Table oracle',7,.3,74.5],
      ['review','ReView',1.4,2.1,91.7]
    ];
    $('planes').innerHTML=rows.map(([id,label,robot,table,success])=>
      '<figure class="'+(id==='review'?'best':'')+'"><div class="im"><img src="media/pull-'+id+'.webp" loading="lazy" alt="PullCube, '+label+'">'+
      '<svg viewBox="0 0 900 900" aria-hidden="true"><g fill="none" stroke="white" stroke-width="5">'+
      '<circle cx="351" cy="438" r="32"/><circle cx="531" cy="571" r="57"/></g></svg></div>'+
      '<figcaption><h3>'+label+'</h3><dl><dt>Robot error</dt><dd class="w">'+robot.toFixed(1)+' px</dd><dt>Table error</dt><dd>'+table.toFixed(1)+' px</dd>'+
      '<dt>Success</dt><dd class="w">'+pct(success)+'</dd></dl></figcaption></figure>').join('');
  }

  function inspect() {
    const buttons=$('inspect').querySelectorAll('button');
    const points=['50% 50%','39% 48.67%','59% 63.44%'];
    buttons.forEach((button,i) => {
      button.onclick=()=>{
        buttons.forEach(b=>b.setAttribute('aria-pressed',b===button));
        const grid=$('planes');
        grid.style.setProperty('--origin',points[i]);
        grid.style.setProperty('--zoom',i===0?1:2.3);
      };
    });
  }
  function robot() {
    for(const [id,title,nominal,no_adapt,review] of [['box','Close Box',30,20,28],['cube','Pick Cube',14,0,9]]){
      $('realbars').insertAdjacentHTML('beforeend','<h3>'+title+'</h3>'+bars({nominal:100*nominal/30,no_adapt:100*no_adapt/30,review:100*review/30}));
      $('strips').insertAdjacentHTML('beforeend','<div><h3>'+title+'</h3><div>'+
        ['Original','Moved','Corrected'].map(label=>'<figure><img loading="lazy" src="media/real-'+id+'-'+label.toLowerCase()+'.webp" alt="'+title+', '+label+' camera view"><figcaption>'+label+'</figcaption></figure>').join('')+'</div></div>');
    }
  }
  let timer;
  $('copy').onclick=async()=>{
    const text=$('bib').textContent;
    try {
      await navigator.clipboard.writeText(text);
      $('copied').textContent='Copied';
    } catch {
      const range=document.createRange(), selection=window.getSelection();
      range.selectNodeContents($('bib'));
      selection.removeAllRanges(); selection.addRange(range);
      let ok=false;
      try {ok=document.execCommand('copy');} catch {}
      $('copied').textContent=ok?'Copied':'Select Copy to save the citation.';
      if(ok) selection.removeAllRanges();
    }
    clearTimeout(timer);
    timer=setTimeout(()=>{$('copied').textContent='';},3000);
  };
  rollouts();
  method();
  explorer();
  results();
  geometry();
  inspect();
  robot();
})();
