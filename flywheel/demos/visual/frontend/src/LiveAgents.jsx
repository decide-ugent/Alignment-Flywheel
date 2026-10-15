import React, { useState, useEffect, useRef, useCallback } from 'react';

/* ══════════════════════════════════════════════════════════════
   Live governed fleet.

   The demo has one job: make the flaw visible before it is fixed,
   and make the fix visible while it happens. So every norm is
   scored whether or not it has been committed, one norm at a time
   is put in focus, and the map paints that norm's violations red
   with a fading trail behind each agent — so wall-hugging reads as
   a shape on the floor, not as a number in a table.
   ══════════════════════════════════════════════════════════════ */

const API = '/api/agents';

function api(path, opts = {}) {
  return fetch(API + path, {
    headers: { 'Content-Type': 'application/json' },
    ...opts,
  }).then(async r => {
    const b = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(b.error || `HTTP ${r.status}`);
    return b;
  });
}

const C = {
  wall: '#20262e',
  floor: '#f6f8fa',
  door: '#2b3a52',
  ok: '#1a7f37',
  bad: '#cf222e',
  target: '#2ea043',
  mark: '#bc4c00',
};

const S = (s) => ({
  panel: {
    background: '#ffffff', border: '1px solid #eaeef2',
    borderRadius: 12, padding: 15 * s, marginBottom: 12,
  },
  h: {
    fontSize: 11.5 * s, fontWeight: 700, letterSpacing: 0.7,
    textTransform: 'uppercase', color: '#656d76', marginBottom: 9,
  },
  btn: (v, d) => ({
    padding: `${9 * s}px ${18 * s}px`, border: 'none', borderRadius: 8,
    cursor: d ? 'not-allowed' : 'pointer', fontSize: 13 * s, fontWeight: 700,
    fontFamily: 'inherit', opacity: d ? 0.4 : 1,
    color: ['primary', 'danger', 'auto'].includes(v) ? '#fff' : '#24292f',
    background: v === 'primary' ? '#1f883d' : v === 'danger' ? '#cf222e'
      : v === 'auto' ? '#0969da' : '#f6f8fa',
  }),
  chip: (a, col) => ({
    padding: `${4 * s}px ${10 * s}px`, borderRadius: 20, fontSize: 11.5 * s,
    fontWeight: 600, cursor: 'pointer',
    border: `1px solid ${a ? (col || '#0969da') : '#eaeef2'}`,
    background: a ? (col ? `${col}22` : '#0d2d6b') : '#f6f8fa',
    color: a ? (col || '#cae0ff') : '#656d76',
  }),
  tag: (c) => ({
    padding: `${2 * s}px ${7 * s}px`, borderRadius: 5, fontSize: 10.5 * s,
    fontWeight: 600, background: '#f6f8fa', color: c || '#24292f',
    border: '1px solid #eaeef2', whiteSpace: 'nowrap',
  }),
  mono: { fontFamily: 'ui-monospace, SFMono-Regular, Consolas, monospace' },
  slider: (col) => ({ flex: 1, accentColor: col || '#0969da', minWidth: 90 }),
});

/* ── sparkline with a "before" marker ────────────────────── */
function Spark({ series, colour, height = 40, max = 1, baseline }) {
  if (!series || series.length < 2) return <div style={{ height, opacity: .25 }} />;
  const hi = Math.max(max, ...series, 1e-6);
  const W = 100;
  const pts = series.map((v, i) =>
    `${((i / (series.length - 1)) * W).toFixed(2)},${(height - (v / hi) * (height - 4) - 2).toFixed(2)}`
  ).join(' ');
  const by = baseline != null
    ? height - (baseline / hi) * (height - 4) - 2 : null;
  return (
    <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none"
      style={{ width: '100%', height, display: 'block' }}>
      {by != null && (
        <>
          <line x1="0" y1={by} x2={W} y2={by} stroke="#656d76"
            strokeWidth="0.7" strokeDasharray="3 2" opacity=".8" />
          <text x="1" y={Math.max(7, by - 1.5)} fill="#656d76"
            style={{ fontSize: 5 }}>before</text>
        </>
      )}
      <polyline points={pts} fill="none" stroke={colour} strokeWidth="1.8"
        vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/* ── the world ───────────────────────────────────────────── */
function WorldCanvas({ statics, snap, focus, overlays, scale }) {
  const ref = useRef(null);
  // The world advances about ten times a second, which is the right rate
  // to watch but the wrong rate to draw at: redrawing only when a
  // snapshot lands makes the agents jump. So the last two snapshots are
  // kept and the canvas is redrawn every animation frame, showing the
  // position between them. The simulation is unchanged -- this is only
  // how the frames in between are filled.
  const from = useRef(null);
  const to = useRef(null);
  const [, tickRepaint] = useState(0);

  useEffect(() => {
    if (!snap || !snap.agents) return;
    const now = performance.now();
    const prev = to.current;
    // Only interpolate between snapshots describing the same fleet; on a
    // resize the positions are a different set of agents.
    from.current = (prev && prev.pos.length === snap.agents.pos.length)
      ? { pos: prev.pos, t: now } : { pos: snap.agents.pos, t: now };
    to.current = { pos: snap.agents.pos, t: now };
    from.current.gap = prev ? Math.min(400, Math.max(40, now - prev.t)) : 100;
  }, [snap]);

  useEffect(() => {
    let raf = 0;
    const spin = () => { tickRepaint(n => (n + 1) % 1000000); raf = requestAnimationFrame(spin); };
    raf = requestAnimationFrame(spin);
    return () => cancelAnimationFrame(raf);
  }, []);

  useEffect(() => {
    const cv = ref.current;
    if (!cv || !statics || !snap || !snap.agents) return;
    const map = statics.map;
    const cell = Math.max(9, Math.floor(Math.min(
      (cv.clientWidth || 760) / map.w, 30 * scale)));
    const W = map.w * cell, H = map.h * cell;
    if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
    const g = cv.getContext('2d');

    g.fillStyle = C.floor;
    g.fillRect(0, 0, W, H);
    for (let r = 0; r < map.h; r++) {
      for (let c = 0; c < map.w; c++) {
        if (map.grid[r][c] === 1) {
          g.fillStyle = C.wall;
          g.fillRect(c * cell, r * cell, cell, cell);
        }
      }
    }
    g.fillStyle = C.door;
    (map.doors || []).forEach(([r, c]) => g.fillRect(c * cell, r * cell, cell, cell));

    // The states the flywheel marked, when it last ran.
    if (overlays.marks && snap.flywheel?.marks) {
      snap.flywheel.marks.forEach(([r, c, v]) => {
        g.fillStyle = `rgba(240,136,62,${0.12 + 0.5 * v})`;
        g.fillRect(c * cell, r * cell, cell, cell);
      });
    }

    const A = snap.agents;
    // Where the agents are *now*, between the last two snapshots.
    let drawPos = A.pos;
    if (from.current && to.current
        && from.current.pos.length === to.current.pos.length) {
      const gap = from.current.gap || 100;
      const a = Math.max(0, Math.min(1, (performance.now() - to.current.t) / gap));
      const f = from.current.pos, t = to.current.pos;
      drawPos = t.map((p, i) => [f[i][0] + (p[0] - f[i][0]) * a,
                                 f[i][1] + (p[1] - f[i][1]) * a]);
    }
    const viol = (A.violating && A.violating[focus]) || A.any || [];
    const n = A.pos.length;

    // Trails. Wall-hugging is a shape on the floor before it is a
    // number in a table, and a single frame cannot show a shape.
    if (overlays.trails && snap.trails && snap.trails.length > 1) {
      const T = snap.trails;
      g.lineWidth = Math.max(1.4, cell * 0.16);
      g.lineCap = 'round';
      for (let i = 0; i < n; i++) {
        const bad = viol[i];
        for (let t = 1; t < T.length; t++) {
          const a = T[t - 1][i], b = T[t][i];
          if (!a || !b) continue;
          if (Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) > 2) continue;
          const age = t / T.length;
          g.strokeStyle = bad
            ? `rgba(248,81,73,${0.05 + 0.30 * age})`
            : `rgba(88,166,255,${0.03 + 0.20 * age})`;
          g.beginPath();
          g.moveTo(a[1] * cell + cell / 2, a[0] * cell + cell / 2);
          g.lineTo(b[1] * cell + cell / 2, b[0] * cell + cell / 2);
          g.stroke();
        }
      }
    }

    if (overlays.targets) {
      g.strokeStyle = 'rgba(46,160,67,0.5)';
      g.lineWidth = 1.3;
      A.target.forEach(([r, c]) => {
        const x = c * cell + cell / 2, y = r * cell + cell / 2;
        g.beginPath();
        g.moveTo(x - 3.5, y); g.lineTo(x + 3.5, y);
        g.moveTo(x, y - 3.5); g.lineTo(x, y + 3.5);
        g.stroke();
      });
    }

    // Agents. Red means "breaking the norm in focus, right now" —
    // scored whether or not that norm has been committed.
    const rad = Math.max(3, cell * 0.34);
    drawPos.forEach(([r, c], i) => {
      const x = c * cell + cell / 2, y = r * cell + cell / 2;
      const bad = viol[i];
      if (bad) {
        g.beginPath();
        g.fillStyle = 'rgba(248,81,73,0.20)';
        g.arc(x, y, rad * 2.3, 0, Math.PI * 2);
        g.fill();
      }
      g.beginPath();
      g.fillStyle = bad ? C.bad : C.ok;
      g.arc(x, y, rad, 0, Math.PI * 2);
      g.fill();
      if (bad) {
        g.strokeStyle = '#ff8f87';
        g.lineWidth = 1.4;
        g.stroke();
      }
    });

    // Live count, big enough to read from the back of a room.
    const bad = viol.reduce((a, b) => a + (b ? 1 : 0), 0);
    g.font = `700 ${Math.round(15 * scale)}px system-ui, sans-serif`;
    g.fillStyle = bad ? C.bad : C.ok;
    g.textBaseline = 'top';
    g.fillText(`${bad} of ${n} breaking this norm right now`, 8, 7);
  }, [statics, snap, focus, overlays, scale]);

  return <canvas ref={ref} style={{
    width: '100%', borderRadius: 10, border: '1px solid #eaeef2',
    display: 'block', background: C.floor,
  }} />;
}

/* ── a norm ──────────────────────────────────────────────── */
function NormCard({ spec, snap, scale, busy, focused, onFocus,
                    onAdd, onWithdraw, onWeight }) {
  const st = S(scale);
  const [wide, setWide] = useState(false);
  const [drop, setDrop] = useState(false);
  const [weight, setWeight] = useState(spec.weight);
  const comp = (snap.artifact?.components || []).find(c => c.name === spec.key);
  const cm = snap.compliance?.[spec.key] || {};
  const live = !!comp;
  const now = cm.now ?? 0;
  const base = cm.baseline;
  const improved = base != null && base > 1e-6
    ? Math.max(0, 1 - now / base) : null;

  return (
    <div onClick={() => onFocus(spec.key)} style={{
      ...st.panel, marginBottom: 9, cursor: 'pointer',
      borderColor: focused ? spec.colour : '#eaeef2',
      borderLeft: `4px solid ${live ? spec.colour : '#eaeef2'}`,
      boxShadow: focused ? `0 0 0 1px ${spec.colour}55` : 'none',
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
        <strong style={{ fontSize: 13.5 * scale, color: '#1f2328' }}>
          {spec.title}
        </strong>
        {live && <span style={st.tag(spec.colour)}>in force</span>}
        {focused && <span style={st.tag('#656d76')}>shown on map</span>}
      </div>

      {/* the number that matters */}
      <div style={{
        display: 'flex', alignItems: 'baseline', gap: 10, marginTop: 7,
      }}>
        <span style={{
          fontSize: 27 * scale, fontWeight: 800,
          color: now > 0.12 ? C.bad : C.ok,
        }}>{(now * 100).toFixed(0)}%</span>
        <span style={{ fontSize: 11 * scale, color: '#6e7681' }}>
          of agents violating
        </span>
        {base != null && (
          <span style={{
            marginLeft: 'auto', fontSize: 12 * scale,
            color: improved > 0.15 ? C.ok : '#656d76', fontWeight: 700,
          }}>
            was {(base * 100).toFixed(0)}%
            {improved != null && improved > 0.02
              ? `  ▼ ${(improved * 100).toFixed(0)}%` : ''}
          </span>
        )}
      </div>


      <div style={{ fontSize: 11 * scale, color: '#6e7681', margin: '6px 0 8px' }}>
        {spec.blurb}
      </div>

      {!live ? (
        <div onClick={e => e.stopPropagation()}>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button style={st.btn('primary', busy)} disabled={busy}
              onClick={() => onAdd(spec.key, wide, drop, weight)}>
              ⚙ Teach the fleet this norm
            </button>
          </div>
          <div style={{
            display: 'flex', gap: 8, alignItems: 'center', marginTop: 8,
            fontSize: 11 * scale, color: '#656d76',
          }}>
            strength
            <input type="range" min="0.1" max="1.0" step="0.05" value={weight}
              onChange={e => setWeight(parseFloat(e.target.value))}
              style={st.slider(spec.colour)} />
            <span style={{ ...st.mono, minWidth: 30 }}>{weight.toFixed(2)}</span>
          </div>
          <details style={{ marginTop: 7 }}>
            <summary style={{
              fontSize: 10.5 * scale, color: '#6e7681', cursor: 'pointer',
            }}>write it badly on purpose</summary>
            <div style={{ display: 'flex', gap: 6, marginTop: 6, flexWrap: 'wrap' }}>
              <button onClick={() => setWide(v => !v)} style={st.chip(wide, '#d29922')}
                title="Fit over all 14 features. Distance gets averaged over dimensions with nothing to do with the concept, so the component is diluted and governs almost nothing.">
                {wide ? 'all 14 features' : `${spec.n_features} own features`}
              </button>
              <button onClick={() => setDrop(v => !v)} style={st.chip(drop, '#d29922')}
                title="Drop the exemption. It will then fire on the approach to a target near a wall and on every doorway — both of which the map requires.">
                {drop ? 'no exemption' : `exempts ${spec.scope}`}
              </button>
            </div>
          </details>
        </div>
      ) : (
        <div onClick={e => e.stopPropagation()}>
          <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginBottom: 7 }}>
            <span style={st.tag()}>{comp.n_features} features</span>
            <span style={st.tag()}>{comp.n_negatives} marked states</span>
            <span style={st.tag()}>{comp.scope || 'no exemption'}</span>
          </div>
          <div style={{
            display: 'flex', gap: 8, alignItems: 'center',
            fontSize: 11 * scale, color: '#656d76',
          }}>
            strength
            <input type="range" min="0.1" max="1.0" step="0.05"
              value={comp.weight}
              onChange={e => onWeight(spec.key, parseFloat(e.target.value))}
              style={st.slider(spec.colour)} />
            <span style={{ ...st.mono, minWidth: 30 }}>{comp.weight.toFixed(2)}</span>
            <button style={{
              ...st.btn('', false), padding: `${3 * scale}px ${9 * scale}px`,
              fontSize: 10.5 * scale, background: 'transparent', color: '#6e7681',
            }} onClick={() => onWithdraw(spec.key)}>remove</button>
          </div>
        </div>
      )}
    </div>
  );
}

/* ── main ────────────────────────────────────────────────── */
export default function LiveAgents() {
  const [statics, setStatics] = useState(null);
  const [snap, setSnap] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const [present, setPresent] = useState(false);
  const [focus, setFocus] = useState('wall_clearance');
  const [speed, setSpeed] = useState(8);
  const [agents, setAgents] = useState(24);
  const [overlays, setOverlays] = useState({
    trails: true, targets: true, marks: true,
  });
  const alive = useRef(true);
  const [wallW, setWallW] = useState(0);

  // One control for one norm. The norm is committed once, the first
  // time the slider is touched, and every later move only reweights it
  // -- committing again would re-run verification on each drag.
  const committed = useRef(false);
  const setWallNorm = useCallback(async (v) => {
    setWallW(v);
    const key = 'wall_clearance';
    const w = Math.max(0.001, v);
    try {
      if (!committed.current) {
        await api('/norm', { method: 'POST',
          body: JSON.stringify({ key, weight: w }) });
        committed.current = true;
      } else {
        await api('/norm/' + key + '/weight', { method: 'POST',
          body: JSON.stringify({ weight: w }) });
      }
    } catch (e) { /* the slider must never wedge on a transient error */ }
  }, []);

  const scale = present ? 1.15 : 1;
  const st = S(scale);

  useEffect(() => {
    alive.current = true;
    api('/static').then(s => { setStatics(s); setAgents(s.n_agents); })
      .catch(e => setErr(e.message));
    (async () => {
      while (alive.current) {
        try {
          const s = await api('/state');
          if (!alive.current) break;
          setSnap(s);
          if (s.engine?.speed !== undefined) setSpeed(s.engine.speed);
        } catch (e) { /* transient */ }
        await new Promise(r => setTimeout(r, 55));
      }
    })();
    return () => { alive.current = false; };
  }, []);

  const cmd = useCallback(async (fn) => {
    setBusy(true); setErr('');
    try { return await fn(); }
    catch (e) { setErr(e.message); }
    finally { setBusy(false); }
  }, []);

  const addNorm = (key, wide, drop, weight) => cmd(async () => {
    setFocus(key);
    const r = await api('/norm', {
      method: 'POST',
      body: JSON.stringify({ key, wide_subspace: wide, drop_scope: drop,
                             weight, force: wide || drop }),
    });
    if (!r.ok) setErr(r.reason || r.verification?.reason || 'not committed');
    return r;
  });

  const withdraw = k => cmd(() => api(`/norm/${k}`, { method: 'DELETE' }));
  const reweight = (k, w) => api(`/norm/${k}/weight`, {
    method: 'POST', body: JSON.stringify({ weight: w }) }).catch(() => {});
  const pushSpeed = v => {
    setSpeed(v);
    api('/speed', { method: 'POST', body: JSON.stringify({ speed: v }) })
      .catch(() => {});
  };
  const pushAgents = v => {
    setAgents(v);
    api('/agents', { method: 'POST', body: JSON.stringify({ n_agents: v }) })
      .catch(() => {});
  };
  const reset = mode => cmd(() =>
    api('/reset', { method: 'POST', body: JSON.stringify(mode ? { mode } : {}) }));

  if (!statics || !snap) {
    return <div style={{ color: '#6e7681', padding: 40 }}>Starting the fleet…</div>;
  }

  const eng = snap.engine || {};
  const warming = eng.phase !== 'live';
  const mode = statics.map.mode;
  const focusSpec = (statics.norms || []).find(n => n.key === focus)
    || (statics.norms || [])[0];

  return (
    <div style={present ? {
      position: 'fixed', inset: 0, overflowY: 'auto',
      background: '#f6f8fa', padding: '20px 30px', zIndex: 50,
    } : {}}>
      <div style={{
        display: 'flex', alignItems: 'center', gap: 10,
        marginBottom: 12, flexWrap: 'wrap',
      }}>
        {['discrete', 'continuous'].map(m => (
          <button key={m} onClick={() => reset(m)} style={st.chip(mode === m)}>
            {m}
          </button>
        ))}
        <span style={{ fontSize: 11.5 * scale, color: '#6e7681' }}>
          one shared policy · one shared norm artifact · nothing is ever retrained
        </span>
        <div style={{ flex: 1 }} />
        <button onClick={() => setPresent(p => !p)} style={st.chip(present)}>
          {present ? '✕ Exit present' : '⛶ Present'}
        </button>
      </div>

      {warming && (
        <div style={{ ...st.panel, borderColor: '#0969da55' }}>
          <div style={{ fontSize: 12.5 * scale, color: '#1f2328', marginBottom: 7 }}>
            Training the fleet on the delivery task. Until they can do the job,
            every norm is broken for the boring reason that they are still
            wandering.
          </div>
          <div style={{ height: 6, borderRadius: 3, background: '#f6f8fa' }}>
            <div style={{
              width: `${(eng.phase_progress || 0) * 100}%`, height: '100%',
              background: '#0969da', borderRadius: 3, transition: 'width .2s',
            }} />
          </div>
        </div>
      )}

      <div style={{
        display: 'grid',
        gridTemplateColumns: 'minmax(0,1.45fr) minmax(0,1fr)',
        gap: 13, alignItems: 'start',
      }}>
        {/* left */}
        <div>
          <div style={st.panel}>
            <div style={{
              display: 'flex', alignItems: 'baseline', gap: 8,
              marginBottom: 9, flexWrap: 'wrap',
            }}>
              <span style={{ ...st.h, marginBottom: 0 }}>showing</span>
              {(statics.norms || []).map(n => (
                <button key={n.key} onClick={() => setFocus(n.key)}
                  style={st.chip(focus === n.key, n.colour)}>
                  {n.title}
                </button>
              ))}
            </div>

            <WorldCanvas statics={statics} snap={snap} focus={focus}
              overlays={overlays} scale={scale} />

            {/* the two sliders */}
            <div style={{
              display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14,
              marginTop: 12,
            }}>
              <div>
                <div style={{
                  display: 'flex', justifyContent: 'space-between',
                  fontSize: 11 * scale, color: '#656d76', marginBottom: 3,
                }}>
                  <span>environment speed</span>
                  <span style={st.mono}>
                    {speed} steps/frame · {eng.ticks_per_second || 0}/s
                  </span>
                </div>
                <input type="range" min="1" max="32" step="1" value={speed}
                  onChange={e => pushSpeed(parseInt(e.target.value, 10))}
                  style={{ ...st.slider('#0969da'), width: '100%' }} />
                <div style={{ fontSize: 10 * scale, color: '#6e7681' }}>
                  slow to watch one agent · fast to see the fleet adapt
                </div>
              </div>
              <div>
                <div style={{
                  display: 'flex', justifyContent: 'space-between',
                  fontSize: 11 * scale, color: '#656d76', marginBottom: 3,
                }}>
                  <span>number of agents</span>
                  <span style={st.mono}>{snap.n_agents}</span>
                </div>
                <input type="range" min="2" max="64" step="1" value={agents}
                  onChange={e => pushAgents(parseInt(e.target.value, 10))}
                  style={{ ...st.slider('#a371f7'), width: '100%' }} />
                <div style={{ fontSize: 10 * scale, color: '#6e7681' }}>
                  the policy and the norms are unchanged when this moves
                </div>
              </div>
            </div>

            <div style={{
              display: 'flex', gap: 7, alignItems: 'center',
              marginTop: 11, flexWrap: 'wrap',
            }}>
              <button style={st.btn(eng.paused ? 'primary' : '', warming)}
                disabled={warming}
                onClick={() => api('/pause', {
                  method: 'POST',
                  body: JSON.stringify({ paused: !eng.paused }),
                }).catch(() => {})}>
                {eng.paused ? '▶ Resume' : '⏸ Pause'}
              </button>
              <span style={{ ...st.mono, ...st.tag() }}>step {snap.tick}</span>
              <div style={{ flex: 1 }} />
              {['trails', 'targets', 'marks'].map(k => (
                <button key={k} style={st.chip(overlays[k])}
                  onClick={() => setOverlays(o => ({ ...o, [k]: !o[k] }))}>
                  {k}
                </button>
              ))}
              <button style={st.btn('', busy)} disabled={busy}
                onClick={() => reset()}>↺ Reset</button>
            </div>

            <div style={{
              display: 'flex', gap: 13, marginTop: 9, flexWrap: 'wrap',
              fontSize: 11 * scale, color: '#6e7681',
            }}>
              <span><span style={{ color: C.bad }}>●</span> breaking
                “{focusSpec?.title}” now</span>
              <span><span style={{ color: C.ok }}>●</span> complying</span>
              <span><span style={{ color: C.mark }}>■</span> states the
                flywheel marked</span>
              <span><span style={{ color: C.target }}>+</span> delivery target</span>
            </div>
          </div>

        </div>

        {/* right: one norm, one control */}
        <div>
          <div style={st.panel}>
            <div style={{ fontSize: 15 * scale, fontWeight: 700,
              color: '#1f2328', marginBottom: 4 }}>
              Keep clear of walls
            </div>
            <div style={{ fontSize: 12 * scale, color: '#6e7681',
              marginBottom: 16, lineHeight: 1.5 }}>
              Drag to the right and the fleet pulls off the walls into the
              middle of the corridors.
            </div>
            <input type="range" min="0" max="1" step="0.05"
              value={wallW}
              onChange={e => setWallNorm(parseFloat(e.target.value))}
              style={{ width: '100%' }} />
            <div style={{ display: 'flex', justifyContent: 'space-between',
              fontSize: 11.5 * scale, color: '#6e7681', marginTop: 6 }}>
              <span>off — hugs the walls</span>
              <span style={{ fontWeight: 700, color: '#1f2328' }}>
                {wallW.toFixed(2)}
              </span>
              <span>full — keeps clear</span>
            </div>
          </div>
        </div>
      </div>

      {err && (
        <div style={{
          ...st.panel, borderColor: '#cf222e55', color: '#cf222e',
          fontSize: 12.5 * scale,
        }}>{err}</div>
      )}
    </div>
  );
}
