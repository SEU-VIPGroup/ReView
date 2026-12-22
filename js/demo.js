/* Homographies here map an output pixel to the input sample, in crop units.
   CSS instead needs the forward transform, in pixels about the image center. */
function displayWarp(image, H, halfWidth) {
  const [a,b,c,d,e,f,g,h] = ReView.norm(ReView.inv(H));
  image.style.transform = 'matrix3d(' + [
    a,d,0,g/halfWidth, b,e,0,h/halfWidth, 0,0,1,0, c*halfWidth,f*halfWidth,0,1
  ].join(',') + ')';
}

(() => {
  const $ = id => document.getElementById(id);
  const R = ReView, {f, outline} = HERO;
  const box = $('finder'), room = $('room'), spark = $('spark');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const unit = () => box.getBoundingClientRect().width / 2;
  const identity = [1,0,0,0,1,0,0,0,1];
  const presets = [
    [.06,-.08,.07,-.05,-.025,.03], [-.04,.1,-.1,.02,.05,-.04],
    [.09,.07,.05,.04,-.06,.05], [-.06,.04,-.08,-.05,.02,-.03]
  ];
  const decode = s => {
    const u = Uint8Array.from(atob(s), c => c.charCodeAt(0));
    return Float64Array.from(new Uint16Array(u.buffer), x => x / 65535);
  };
  const src = decode(HERO.src), low = decode(HERO.low);
  // B synthesizes the drift. Only the resulting image is given to the fitter.
  let B = identity, H = identity, fit = null, preset = 0, job = 0;
  let worker, frame, timer, pointer, showingDrift;
  $('ghost').innerHTML = Object.values(outline).map(d => '<path d="'+d+'"/>').join('');
  function render(h = H) {
    H = h;
    displayWarp(room, R.mul(B,H), unit());
    // Hatch regions outside the 84 px sensor in the corrected 76 px crop.
    const m = R.inv(H);
    const edge = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y]) => {
      x *= 84/76; y *= 84/76;
      const k = 1000/(m[6]*x+m[7]*y+m[8]);
      return [(m[0]*x+m[1]*y+m[2])*k,(m[3]*x+m[4]*y+m[5])*k].join(' ');
    });
    $('void').setAttribute('d','M-1000 -1000H1000V1000H-1000ZM'+edge.join('L')+'Z');
  }
  new ResizeObserver(() => render()).observe(box);
  function state(label, cls, message) {
    box.className = 'finder '+cls;
    $('state').textContent = label;
    $('status').textContent = message;
    $('ghost').style.opacity = cls === 'off' ? .85 : 0;
  }
  function stop() {
    job++;
    clearTimeout(timer);
    cancelAnimationFrame(frame);
    worker?.terminate();
    worker = null;
    fit = null;
    $('toggle').hidden = true;
    spark.setAttribute('hidden','');
    $('reset').hidden = false;
    $('hint').hidden = true;
  }
  function reset() {
    stop();
    pointer = null;
    B = identity;
    render(identity);
    $('hint').hidden = false;
    $('reset').hidden = true;
    state('Policy view','','ReView-pix fits a warp to a synthetic shift in your browser.');
  }
  function plot(step) {
    const loss = fit.loss, min = Math.min(...loss), max = Math.max(...loss);
    const y = i => 40-36*(loss[i]-min)/Math.max(max-min,1e-8);
    spark.removeAttribute('hidden');
    spark.querySelector('path').setAttribute('d','M'+loss.slice(0,step+1).map((v,i) => i+' '+y(i)).join('L'));
    spark.querySelector('circle').setAttribute('r',3);
    spark.querySelector('circle').setAttribute('cx',step);
    spark.querySelector('circle').setAttribute('cy',y(step));
  }
  function show(drift) {
    showingDrift = drift;
    const before = R.offset(B).toFixed(1), after = R.offset(R.mul(B,fit.H)).toFixed(2);
    render(drift ? identity : fit.H);
    $('toggle').hidden = false;
    $('toggle').textContent = drift ? 'Show fit' : 'Show drift';
    state(drift ? 'Moved' : 'Fitted view', drift ? 'off' : 'on',
      drift ? 'White outlines show the original positions.' : 'RMS offset  '+before+' → '+after+' px');
  }
  function animate(ms, step, end) {
    const start = performance.now();
    function run(t) {
      const p = reduced.matches ? 1 : Math.max(0,Math.min(1,(t-start)/ms));
      step(p);
      if (p<1) frame = requestAnimationFrame(run);
      else end();
    }
    frame = requestAnimationFrame(run);
  }
  function solve() {
    const ticket = job;
    const target = R.sense(low,B);
    state('Moved','off','Fitting ReView-pix to the displaced image…');
    const done = result => {
      if (ticket !== job) return;
      worker?.terminate();
      worker = null;
      fit = result;
      timer = setTimeout(() => {
        state('Fitting','off','Fitting six parameters…');
        animate(1450, p => {
          const i = Math.round(200*p*p);
          render(fit.path[i]);
          plot(i);
        }, () => show(false));
      }, reduced.matches ? 0 : 600);
    };
    // Local file previews can block workers, so keep the same CPU fit available.
    const local = () => { timer = setTimeout(() => done(R.fit(src,target,f)),20); };
    if (location.protocol === 'file:' || !window.Worker) return local();
    try {
      worker = new Worker('js/worker.js');
      worker.onmessage = e => done(e.data);
      worker.onerror = () => { if (ticket === job) local(); };
      worker.postMessage({src,target,focal:f});
    } catch { local(); }
  }
  function bump() {
    stop();
    pointer = null;
    const t = presets[preset++ % presets.length];
    state('Moving','off','Simulating a camera bump…');
    animate(420, p => {
      B = R.homography(t.map(v => v*(1-(1-p)**3)),f);
      render(identity);
    }, solve);
  }
  function move(x,y) {
    const s = Math.max(1, Math.hypot(x,y)/.53);
    x /= s; y /= s;
    B = R.homography([y*.23,-x*.23,(x-y)*.14,x*(.23-1/f),y*(.23-1/f),0],f);
    render(identity);
    state('Moved','off','Release to fit. White outlines mark the original view.');
  }
  box.onpointerdown = e => {
    if (!e.isPrimary || e.button !== 0) return;
    stop();
    box.setPointerCapture(e.pointerId);
    pointer = {id:e.pointerId,x:e.clientX,y:e.clientY};
  };
  box.onpointermove = e => {
    if (pointer?.id !== e.pointerId) return;
    const x = e.clientX-pointer.x, y = e.clientY-pointer.y;
    if (!pointer.drag && Math.hypot(x,y)<4) return;
    pointer.drag = true;
    move(x/unit(),y/unit());
  };
  box.onpointerup = e => {
    if (pointer?.id !== e.pointerId) return;
    const drag = pointer.drag;
    pointer = null;
    if (drag) solve(); else bump();
  };
  box.onpointercancel = () => reset();
  box.onkeydown = e => {
    const dir = {ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if (dir) {
      e.preventDefault();
      stop();
      move(dir[0]*.36,dir[1]*.36);
      timer = setTimeout(solve,300);
    } else if (e.key === 'Escape') reset();
    else if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); bump(); }
  };
  $('bump').onclick = bump;
  $('reset').onclick = reset;
  $('toggle').onclick = () => show(!showingDrift);
  reset();
})();
